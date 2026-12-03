"""
requests.verified
~~~~~~~~~~~~~~~~~

Verified, resumable streaming downloads for :meth:`Session.get_verified`.

A *manifest* fixes the expected body before any network contact: its exact
``size`` in bytes, the ``block_size`` used for chunking, and one lowercase
hex SHA-256 digest per block ordered by offset. The wrapper installed on the
streaming :class:`~requests.models.Response` only releases bytes of a block
once that block's digest has been verified, so callers can never observe
unauthenticated content. If the connection drops or the body ends early, a
single suffix GET is issued against the final URL of the original request,
resuming at the start of the first unverified block; already verified bytes
are never delivered twice.

The body is never written to disk and, apart from the network's own buffers
and the bytes handed back to the caller, at most two block-sized body buffers
are held at any time (one block being verified, one verified block awaiting
delivery).
"""

import hashlib
import hmac
import io
import re
from http.client import HTTPException

from urllib3.exceptions import HTTPError as Urllib3HTTPError

from .exceptions import ContentIntegrityError, RequestException

#: Exceptions raised by the socket / urllib3 / requests layers while a body is
#: being read. Any of these may leave the connection unusable with the body
#: truncated, which is exactly the situation recovery is designed for.
_NETWORK_READ_ERRORS = (Urllib3HTTPError, HTTPException, OSError, RequestException)

_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONTENT_RANGE_RE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)\Z")


def _validate_manifest(size, block_size, sha256_blocks):
    """Validate a block manifest *before* anything touches the network.

    Returns the digests as a tuple. Raises :class:`ValueError` if any
    parameter is missing, mistyped, or internally inconsistent.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer number of bytes")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer number of bytes")

    if isinstance(sha256_blocks, (str, bytes)) or not hasattr(
        sha256_blocks, "__iter__"
    ):
        raise ValueError(
            "sha256_blocks must be an iterable of 64-character lowercase "
            "hexadecimal SHA-256 digests, one per block"
        )

    digests = tuple(sha256_blocks)
    if not digests:
        raise ValueError("sha256_blocks must contain at least one digest")
    for index, digest in enumerate(digests):
        if not isinstance(digest, str) or _HEX64_RE.match(digest) is None:
            raise ValueError(
                f"sha256_blocks[{index}] is not a 64-character lowercase "
                "hexadecimal SHA-256 digest"
            )

    expected_blocks, remainder = divmod(size, block_size)
    if remainder:
        expected_blocks += 1
    if len(digests) != expected_blocks:
        raise ValueError(
            f"sha256_blocks has {len(digests)} entries but size={size} with "
            f"block_size={block_size} requires {expected_blocks}"
        )

    return digests


def check_verified_encoding(response):
    """Validate the transfer encoding of a verified-download response.

    The body is authenticated byte-for-byte against the manifest, so any
    transport content encoding other than absent/``identity`` is rejected.
    """
    encoding = response.headers.get("Content-Encoding")
    if encoding is not None and encoding.lower() != "identity":
        raise ContentIntegrityError(
            f"unsupported Content-Encoding {encoding!r}: verified downloads "
            "require no content encoding or 'identity'",
            response=response,
        )


def check_verified_final_response(response):
    """Validate the status and encoding of the first final response."""
    if response.status_code != 200:
        raise ContentIntegrityError(
            f"expected final HTTP 200, got {response.status_code} for "
            f"{response.url!r}",
            response=response,
        )
    check_verified_encoding(response)


class _Truncated(OSError):
    """Internal signal: the live stream ended before the current block did."""


class _VerifiedRaw:
    """Raw-body wrapper that authenticates blocks and resumes truncated reads.

    This object stands in for the urllib3 ``HTTPResponse`` on
    :attr:`Response.raw`. It implements the file-like surface that Requests
    and callers use (:meth:`read`, :meth:`stream`, :meth:`read1`,
    :meth:`readinto`, :meth:`close`, :meth:`release_conn`, ...) while
    guaranteeing that only verified bytes ever leave the object.
    """

    def __init__(
        self,
        response,
        session,
        final_prepared,
        send_settings,
        size,
        block_size,
        digests,
    ):
        self._response = response
        self._session = session
        #: Final PreparedRequest of the original, fully redirected GET. Its
        #: headers carry the same authentication, cookies and proxy headers;
        #: send_settings carry the same TLS/proxy/timeout configuration.
        self._final_prepared = final_prepared
        self._send_settings = send_settings

        self._size = size
        self._block_size = block_size
        self._digests = digests

        self._raw = response.raw
        #: Index of the block currently being filled / verified.
        self._block_index = 0
        #: Bytes received for the block currently being verified.
        self._block = bytearray()
        #: Defensive spill buffer for bytes read past a block boundary.
        self._prefix = bytearray()
        #: Verified bytes not yet handed to the caller (<= block_size).
        self._verified = bytearray()
        #: Bytes delivered to the caller; never exceeds the verified extent.
        self._delivered = 0
        self._done = False
        self._closed = False
        self._fatal = None
        #: Only one recovery GET is ever attempted.
        self._resumes_left = 1
        #: While positive, incoming bytes are discarded instead of buffered.
        #: Used to drain the already-verified prefix when a recovery returns
        #: a full 200 response.
        self._skip = 0

    # ------------------------------------------------------------------ #
    # File-like surface used by requests.models.Response and callers.
    # Every byte-returning method goes through read(), so nothing can leak
    # unverified content.
    # ------------------------------------------------------------------ #
    def read(self, amt=None, decode_content=None, cache_content=False):
        if self._fatal is not None:
            raise self._fatal
        if self._closed:
            if self._done:
                # A fully verified, then closed, response simply reads EOF.
                return b""
            raise ContentIntegrityError("cannot read from a closed verified response")
        if amt is None or amt < 0:
            chunks = []
            while True:
                chunk = self._read(self._block_size)
                if not chunk:
                    return b"".join(chunks)
                chunks.append(chunk)
        if amt == 0:
            return b""
        return self._read(amt)

    def read1(self, amt=-1, decode_content=None):
        # urllib3's read1 never crosses a response boundary; with verification
        # in place every returned byte must be a verified one anyway, so it is
        # simply a bounded (or unbounded, for negative amounts) read.
        return self.read(amt)

    def readinto(self, buffer):
        chunk = self.read(len(buffer))
        end = len(chunk)
        buffer[:end] = chunk
        return end

    def stream(self, amt=65536, decode_content=None):
        """Mirror urllib3's ``HTTPResponse.stream`` for ``iter_content``."""
        if amt is None:
            while True:
                chunk = self.read(self._block_size)
                if not chunk:
                    break
                yield chunk
            return
        while True:
            chunk = self.read(amt)
            if not chunk:
                break
            yield chunk

    def close(self):
        """Release the underlying connection without blocking on a network read.

        Closing is only socket/connection teardown; it never completes
        verification. Closing before the body is fully verified is recorded as
        a fatal :class:`ContentIntegrityError`, so an interrupted read never
        delivers bytes or triggers a recovery and every later read keeps
        raising. Closing after a complete, verified download is a normal
        teardown and does not raise.
        """
        if not self._done and self._fatal is None:
            self._fatal = ContentIntegrityError(
                "verified response was closed before the body was fully verified",
                response=self._response,
            )
        self._closed = True
        self._close_raw()

    def release_conn(self):
        raw = self._raw
        if raw is not None:
            release = getattr(raw, "release_conn", None)
            if release is not None:
                release()

    @property
    def closed(self):
        if self._closed:
            return True
        raw = self._raw
        return bool(getattr(raw, "closed", False))

    @property
    def headers(self):
        return self._raw.headers

    @property
    def url(self):
        return self._response.url

    def fileno(self):
        return self._raw.fileno()

    def flush(self):
        flush = getattr(self._raw, "flush", None)
        if flush is not None:
            flush()

    def tell(self):
        return self._delivered

    def readable(self):
        return True

    def seekable(self):
        return False

    def writable(self):
        return False

    def isatty(self):
        return False

    def supports_chunked_reads(self):
        # Chunked reads would expose raw, unauthenticated framing.
        return False

    def read_chunked(self, *args, **kwargs):
        raise io.UnsupportedOperation(
            "chunked reads are not supported on verified responses"
        )

    def readline(self, *args, **kwargs):
        raise io.UnsupportedOperation(
            "readline() is not supported on verified responses"
        )

    def seek(self, *args, **kwargs):
        raise io.UnsupportedOperation("verified responses are not seekable")

    def truncate(self, *args, **kwargs):
        raise io.UnsupportedOperation("verified responses are not writable")

    def writelines(self, *args, **kwargs):
        raise io.UnsupportedOperation("verified responses are not writable")

    def write(self, *args, **kwargs):
        raise io.UnsupportedOperation("verified responses are not writable")

    # ------------------------------------------------------------------ #
    # Core read path
    # ------------------------------------------------------------------ #
    def _read(self, amt):
        """Return up to ``amt`` verified bytes, resuming the connection if
        the current one truncates.

        Invariant on internal body buffering: at most one block is being
        verified (``_block``) and at most one verified block waits to be
        handed out (``_verified``), so the wrapper never holds more than two
        block sizes of the body. To keep that invariant, a single call
        verifies at most one new block (it behaves like a short read when
        ``amt`` spans more blocks; callers such as ``iter_content`` and
        ``content`` simply keep reading). Buffered verified bytes are always
        consumed first, so no second verified block is ever stacked on an
        unconsumed one.
        """
        if self._fatal is not None:
            raise self._fatal
        if self._closed:
            raise ContentIntegrityError("cannot read from a closed verified response")

        if self._verified:
            # Drain buffered verified bytes before verifying anything new.
            chunk = bytes(self._verified[:amt])
            del self._verified[: len(chunk)]
            self._delivered += len(chunk)
            return chunk

        while not self._done:
            try:
                if not self._verify_next_block():
                    break  # clean end of body
            except _NETWORK_READ_ERRORS as exc:
                self._handle_interruption(exc)
                continue
            # A concurrent close() during the (possibly blocking) read above
            # is fatal: never hand back bytes it produced, never resume.
            if self._fatal is not None:
                raise self._fatal
            if self._closed:
                raise ContentIntegrityError(
                    "verified response was closed before the body was fully " "verified"
                )
            # Exactly one block moved into the verified buffer; hand back as
            # much of it as the caller asked for, keeping the rest buffered.
            chunk = bytes(self._verified[:amt])
            del self._verified[: len(chunk)]
            self._delivered += len(chunk)
            return chunk
        return b""

    def _verify_next_block(self):
        """Ensure at least one fully verified block is buffered.

        Returns False when the body has ended cleanly with nothing more to
        verify. Raises network errors for the caller to recover from and
        :class:`ContentIntegrityError` for permanent manifest violations.
        """
        if self._block_index >= len(self._digests):
            # All blocks verified: the body must end at exactly `size`.
            self._confirm_end_of_body()
            return False

        block_start = self._block_index * self._block_size
        expect = min(self._block_size, self._size - block_start)
        self._read_into_block(expect)
        if len(self._block) < expect:
            # The stream ended before the block was complete; the caller turns
            # this short read into a recovery attempt (or a fatal error).
            raise _Truncated(
                f"block {self._block_index} ended after {len(self._block)} of "
                f"{expect} bytes"
            )

        digest = hashlib.sha256(self._block).hexdigest()
        if not hmac.compare_digest(digest, self._digests[self._block_index]):
            self._fail(
                f"sha256 mismatch on block {self._block_index}: expected "
                f"{self._digests[self._block_index]}, got {digest}"
            )

        self._verified.extend(self._block)
        self._block = bytearray()
        self._block_index += 1
        return True

    def _read_into_block(self, need):
        """Fill ``self._block`` up to ``need`` bytes, honoring any active
        skip and preserving bytes read past the block boundary."""
        if self._prefix:
            take = min(len(self._prefix), need)
            self._block.extend(self._prefix[:take])
            del self._prefix[:take]
            need -= take

        while len(self._block) < need:
            chunk = self._read_raw(need - len(self._block))
            if not chunk:
                return
            take = min(len(chunk), need)
            self._block.extend(chunk[:take])
            if take < len(chunk):
                # Defensive: urllib3 caps read(amt), but keep the boundary
                # exact regardless of the underlying implementation.
                self._prefix.extend(chunk[take:])
                return

    def _read_raw(self, amt):
        """Read from the live raw response, discarding the already verified
        prefix when a recovery returned a full 200.

        The skipped prefix is drained a block at a time rather than in the
        caller's (possibly one-byte) amounts, so a large prefix does not turn
        into one system call per byte.
        """
        while self._skip:
            dropped = self._raw.read(
                min(self._block_size, self._skip), decode_content=False
            )
            if not dropped:
                raise _Truncated(
                    "recovery 200 response ended inside the already verified prefix"
                )
            self._skip -= len(dropped)
        return self._raw.read(amt, decode_content=False)

    def _confirm_end_of_body(self):
        """Probe for a byte beyond the manifest; the body must end exactly at
        ``size``. Extra bytes are a permanent failure.

        If the probe connection breaks, the single recovery request settles
        the question; after recovery the probe is repeated so that a full 200
        response is drained past the manifest and any extra byte is still
        detected.
        """
        while True:
            try:
                extra = self._read_raw(1)
            except _NETWORK_READ_ERRORS as exc:
                self._handle_interruption(exc, at_end=True)
                if self._done:  # a 416 proved there is no byte at `size`
                    return
                continue
            if extra:
                self._fail(
                    f"body has more than the declared {self._size} bytes "
                    f"(extra byte at offset {self._size})"
                )
            self._done = True
            return

    # ------------------------------------------------------------------ #
    # Recovery
    # ------------------------------------------------------------------ #
    def _handle_interruption(self, exc, at_end=False):
        if self._closed or self._fatal is not None:
            raise self._fatal or ContentIntegrityError(
                "verified response closed before the body was fully verified"
            )
        if self._resumes_left <= 0:
            self._fail(
                "connection truncated and the single recovery request has "
                f"already been used ({exc!r})"
            )
        self._resumes_left -= 1

        # Discard the half-received block: its bytes are re-fetched.
        self._block = bytearray()
        self._prefix = bytearray()
        if at_end:
            # Every manifest byte is already verified; only the exact end of
            # the body remains to be confirmed.
            resume_offset = self._size
        else:
            resume_offset = self._block_index * self._block_size
        self._skip = 0
        self._close_raw()

        try:
            response = self._send_resume(resume_offset)
        except _NETWORK_READ_ERRORS as resume_exc:
            self._fail(f"recovery request failed: {resume_exc!r}")

        self._raw = response.raw
        self._response.headers = response.headers
        self._response.status_code = response.status_code

        status = response.status_code
        if at_end and status == 416:
            # bytes=size- is unsatisfiable: the resource contains no byte at
            # offset `size`. Since all `size` manifest bytes already verified,
            # the body ends exactly there.
            self._done = True
            self._close_raw()
            return
        if status == 206:
            self._validate_partial(response, resume_offset, at_end)
        elif status == 200:
            check_verified_encoding(response)
            if at_end:
                # A whole new body where none should remain: it must end again
                # exactly after `size` bytes; the next probe settles this.
                self._skip = self._size
            else:
                # Re-read from the start; the verified prefix is skipped, not
                # re-delivered.
                self._skip = resume_offset
        else:
            self._fail(
                f"recovery request returned HTTP {status}, expected 200 or 206",
                response=response,
            )

    def _send_resume(self, offset):
        prepared = self._final_prepared.copy()
        prepared.headers["Accept-Encoding"] = "identity"
        prepared.headers["Range"] = f"bytes={offset}-"
        # Recovery targets the final URL of the original request and must not
        # follow redirects; the copied request already points at that URL.
        # Session response hooks fire only on the verified final response.
        prepared.hooks = {"response": []}
        settings = dict(self._send_settings)
        settings["allow_redirects"] = False
        return self._session.send(prepared, **settings)

    def _validate_partial(self, response, offset, at_end):
        check_verified_encoding(response)
        content_range = response.headers.get("Content-Range")
        match = _CONTENT_RANGE_RE.match(content_range) if content_range else None
        if match is None:
            self._fail(
                "invalid or missing Content-Range on 206 recovery response: "
                f"{content_range!r}",
                response=response,
            )
        start, end, total = (int(part) for part in match.groups())
        if start != offset or end != self._size - 1 or total != self._size:
            self._fail(
                f"recovery Content-Range {content_range!r} does not cover "
                f"bytes {offset}-{self._size - 1}/{self._size}",
                response=response,
            )
        if at_end:
            # A satisfiable suffix starting at (or after) `size` proves the
            # body is longer than the manifest.
            self._fail(
                f"server advertised content from offset {start} in response "
                "to an end-of-body recovery request",
                response=response,
            )

    # ------------------------------------------------------------------ #
    # Failure handling
    # ------------------------------------------------------------------ #
    def _fail(self, message, response=None):
        self._close_raw()
        if self._fatal is None:
            self._fatal = ContentIntegrityError(
                message, response=response or self._response
            )
        raise self._fatal

    def _close_raw(self):
        raw = self._raw
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass
