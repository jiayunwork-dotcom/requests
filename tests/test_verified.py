"""Tests for :meth:`requests.Session.get_verified`.

These tests use a local in-process HTTP server so they never need external
network access. The server can answer range requests, simulate a mid-body
connection drop (once), and force a ``Content-Encoding`` or redirect.
"""

import hashlib
import http.client
import io
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import requests
from requests.exceptions import ContentIntegrityError

BODY = bytes((i * 7 + 3) % 256 for i in range(100))
BLOCK = 16
DIGESTS = [
    hashlib.sha256(BODY[i : i + BLOCK]).hexdigest() for i in range(0, len(BODY), BLOCK)
]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    body = b""
    drop_after = None
    drop_used = False
    force_encoding = None
    redirect_to = None
    require_auth = None
    calls = []

    def log_message(self, fmt, *args):  # silence test output
        pass

    def do_GET(self):
        type(self).calls.append(
            f"GET {self.path} range={self.headers.get('Range')} "
            f"enc={self.headers.get('Accept-Encoding')} "
            f"auth={self.headers.get('Authorization')}"
        )
        if type(self).require_auth is not None:
            if self.headers.get("Authorization") != type(self).require_auth:
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        if type(self).redirect_to and self.path != type(self).redirect_to:
            self.send_response(302)
            self.send_header("Location", type(self).redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        body = type(self).body
        start = 0
        partial = False
        rng = self.headers.get("Range")
        if rng:
            start = int(rng[6:].split("-")[0])
            if start >= len(body):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(body)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            partial = True

        piece = body[start:]
        drop = type(self).drop_after
        if drop is not None and not type(self).drop_used and len(piece) > drop:
            piece = piece[:drop]
            type(self).drop_used = True
        else:
            drop = None

        self.send_response(206 if partial else 200)
        if partial:
            self.send_header(
                "Content-Range",
                f"bytes {start}-{start + len(piece) - 1}/{len(body)}",
            )
        if type(self).force_encoding:
            self.send_header("Content-Encoding", type(self).force_encoding)
        self.send_header("Content-Length", str(len(piece)))
        if drop is not None:
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(piece)
            if drop is not None:
                self.wfile.flush()
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self.connection.close()
                except OSError:
                    pass
        except (BrokenPipeError, ConnectionResetError):
            pass


class LocalServer:
    def __init__(self, body=BODY, **opts):
        _Handler.body = body
        _Handler.drop_after = opts.get("drop_after")
        _Handler.drop_used = False
        _Handler.force_encoding = opts.get("force_encoding")
        _Handler.redirect_to = opts.get("redirect_to")
        _Handler.require_auth = opts.get("require_auth")
        _Handler.calls = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self):
        host, port = self.httpd.server_address
        return f"http://{host}:{port}/artifact"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    @property
    def log(self):
        return list(_Handler.calls)


def open_verified(server, session=None, **kwargs):
    session = session or requests.Session()
    kwargs.setdefault("size", len(BODY))
    kwargs.setdefault("block_size", BLOCK)
    kwargs.setdefault("sha256_blocks", DIGESTS)
    return session, session.get_verified(server.url, **kwargs)


# --------------------------------------------------------------------------- #
# Manifest validation (before any network contact)
# --------------------------------------------------------------------------- #
def test_manifest_validation_errors():
    good = DIGESTS
    cases = [
        dict(size=0, block_size=BLOCK, sha256_blocks=good),
        dict(size=-1, block_size=BLOCK, sha256_blocks=good),
        dict(size=True, block_size=BLOCK, sha256_blocks=good),
        dict(size=100, block_size=0, sha256_blocks=good),
        dict(size=100, block_size=1.5, sha256_blocks=good),
        dict(size=100, block_size=BLOCK, sha256_blocks="nope"),
        dict(size=100, block_size=BLOCK, sha256_blocks=[]),
        dict(size=100, block_size=BLOCK, sha256_blocks=[d.upper() for d in good]),
        dict(size=100, block_size=BLOCK, sha256_blocks=good + [good[0]]),
        dict(size=96, block_size=BLOCK, sha256_blocks=good),
    ]
    with LocalServer() as server:
        for kwargs in cases:
            with pytest.raises(ValueError):
                requests.Session().get_verified(server.url, **kwargs)
        assert _Handler.calls == []  # nothing was sent


def test_unknown_kwargs_rejected():
    with LocalServer() as server:
        with pytest.raises(TypeError):
            requests.Session().get_verified(
                server.url,
                size=len(BODY),
                block_size=BLOCK,
                sha256_blocks=DIGESTS,
                stream=False,
            )


# --------------------------------------------------------------------------- #
# Happy path and shared read progress
# --------------------------------------------------------------------------- #
def test_full_iter_content():
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.status_code == 200
        assert r.is_verified is True
        assert b"".join(r.iter_content(7)) == BODY
        assert r.raw.read(8) == b""
        s.close()


def test_raw_read_and_content_share_progress():
    with LocalServer() as server:
        s, r = open_verified(server)
        head = b""
        while len(head) < 20:
            head += r.raw.read(20 - len(head))
        assert head == BODY[:20]
        assert head + r.content == BODY
        assert r._content_consumed is True
        s.close()


def test_unbounded_and_negative_and_zero_reads():
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.raw.read() == BODY
        s.close()
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.raw.read(-1) == BODY
        s.close()
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.raw.read(0) == b""
        s.close()


def test_read1_readinto_tell():
    with LocalServer() as server:
        s, r = open_verified(server)
        first = r.raw.read1(BLOCK)
        assert first == BODY[: len(first)]
        assert r.raw.tell() == len(first)
        buf = bytearray(20)
        n = r.raw.readinto(buf)
        assert bytes(buf[:n]) == BODY[len(first) : len(first) + n]
        assert r.raw.tell() == len(first) + n
        s.close()


def test_identity_is_requested_and_accepted():
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.content == BODY
        assert all("enc=identity" in line for line in server.log)
        s.close()


def test_identity_encoding_header_allowed():
    with LocalServer(force_encoding="identity") as server:
        s, r = open_verified(server)
        assert r.content == BODY
        s.close()


def test_gzip_encoding_rejected():
    with LocalServer(force_encoding="gzip") as server:
        with pytest.raises(ContentIntegrityError):
            open_verified(server)


def test_non_200_rejected():
    with LocalServer(require_auth="Bearer x") as server:
        with pytest.raises(ContentIntegrityError):
            open_verified(server)


def test_short_final_block_and_single_block():
    body = BODY[: 6 * BLOCK + 5]
    digests = [
        hashlib.sha256(body[i : i + BLOCK]).hexdigest()
        for i in range(0, len(body), BLOCK)
    ]
    with LocalServer(body) as server:
        s = requests.Session()
        r = s.get_verified(
            server.url, size=len(body), block_size=BLOCK, sha256_blocks=digests
        )
        assert r.content == body
        s.close()

    one = b"only-one-block"
    with LocalServer(one) as server:
        s = requests.Session()
        r = s.get_verified(
            server.url,
            size=len(one),
            block_size=64,
            sha256_blocks=[hashlib.sha256(one).hexdigest()],
        )
        assert r.content == one
        s.close()


# --------------------------------------------------------------------------- #
# Integrity failures
# --------------------------------------------------------------------------- #
def test_digest_mismatch_is_sticky():
    bad = list(DIGESTS)
    bad[2] = hashlib.sha256(b"x" * BLOCK).hexdigest()
    with LocalServer() as server:
        s, r = open_verified(server, sha256_blocks=bad)
        with pytest.raises(ContentIntegrityError):
            r.content
        with pytest.raises(ContentIntegrityError) as info:
            r.raw.read(10)
        # The same exception object keeps being raised.
        with pytest.raises(ContentIntegrityError) as info2:
            r.content
        assert info.value is info2.value
        s.close()


def test_extra_bytes_rejected():
    with LocalServer(BODY + b"extra") as server:
        s, r = open_verified(server)
        with pytest.raises(ContentIntegrityError):
            r.content
        s.close()


def test_no_unverified_byte_leaks():
    bad = list(DIGESTS)
    bad[1] = hashlib.sha256(b"z" * BLOCK).hexdigest()
    with LocalServer() as server:
        s, r = open_verified(server, sha256_blocks=bad)
        assert r.raw.read(BLOCK) == BODY[:BLOCK]
        with pytest.raises(ContentIntegrityError):
            r.raw.read(BLOCK)
        s.close()


# --------------------------------------------------------------------------- #
# Recovery after a dropped / truncated connection
# --------------------------------------------------------------------------- #
def test_resume_with_206():
    with LocalServer(drop_after=37) as server:
        s, r = open_verified(server)
        assert r.content == BODY
        assert len(server.log) == 2
        assert "range=bytes=32-" in server.log[1]
        s.close()


def test_half_block_discarded_on_resume():
    with LocalServer(drop_after=18) as server:
        s, r = open_verified(server)
        first = b""
        while len(first) < BLOCK:
            first += r.raw.read(BLOCK - len(first))
        assert first == BODY[:BLOCK]
        assert r.content == BODY[BLOCK:]
        assert f"range=bytes={BLOCK}-" in server.log[-1]
        s.close()


def test_resume_into_short_final_block():
    body = BODY[: 6 * BLOCK + 5]
    digests = [
        hashlib.sha256(body[i : i + BLOCK]).hexdigest()
        for i in range(0, len(body), BLOCK)
    ]
    with LocalServer(body, drop_after=6 * BLOCK + 2) as server:
        s = requests.Session()
        r = s.get_verified(
            server.url, size=len(body), block_size=BLOCK, sha256_blocks=digests
        )
        assert r.content == body
        assert f"range=bytes={6 * BLOCK}-" in server.log[-1]
        s.close()


def test_resume_with_full_200_skips_verified_prefix():
    with LocalServer(drop_after=40) as server:
        original = _Handler.do_GET

        def do_get_200(self):
            if self.headers.get("Range"):
                _Handler.calls.append(f"RECOVERY range={self.headers['Range']}")
                del self.headers["Range"]
            return original(self)

        _Handler.do_GET = do_get_200
        try:
            s, r = open_verified(server)
            assert r.content == BODY
            assert any(
                line.startswith("RECOVERY range=bytes=32-") for line in server.log
            )
        finally:
            _Handler.do_GET = original
        s.close()


def test_recovery_does_not_follow_redirects():
    with LocalServer(drop_after=20) as server:
        s, r = open_verified(server)
        original = s.send

        def checked_send(prep, **kw):
            if prep.headers.get("Range"):
                assert kw["allow_redirects"] is False
            return original(prep, **kw)

        s.send = checked_send
        assert r.content == BODY
        s.close()


def test_recovery_bad_content_range_rejected():
    with LocalServer(drop_after=20) as server:
        s, r = open_verified(server)
        original = s.send

        def lying_send(prep, **kw):
            resp = original(prep, **kw)
            if prep.headers.get("Range"):
                resp.headers["Content-Range"] = "bytes 0-99/101"
            return resp

        s.send = lying_send
        with pytest.raises(ContentIntegrityError):
            r.content
        s.close()


def test_recovery_failure_is_fatal_and_only_one_attempt():
    with LocalServer(drop_after=20) as server:
        s, r = open_verified(server)
        original = s.send
        range_requests = []

        def failing_send(prep, **kw):
            if prep.headers.get("Range"):
                range_requests.append(prep)
                raise requests.ConnectionError("boom")
            return original(prep, **kw)

        s.send = failing_send
        with pytest.raises(ContentIntegrityError):
            r.content
        with pytest.raises(ContentIntegrityError):
            r.raw.read(5)
        assert len(range_requests) == 1
        s.close()


def test_second_truncation_is_fatal():
    with LocalServer(drop_after=20) as server:
        s, r = open_verified(server)
        original = s.send

        def truncate_recovery(prep, **kw):
            resp = original(prep, **kw)
            if prep.headers.get("Range"):
                # The recovery stream itself ends almost immediately.
                resp.raw._fp.fp = io.BytesIO(b"short")
            return resp

        s.send = truncate_recovery
        with pytest.raises(ContentIntegrityError):
            r.content
        s.close()


def test_end_of_body_probe_recovery_416():
    with LocalServer() as server:
        s, r = open_verified(server)
        got = b""
        while len(got) < len(BODY):
            got += r.raw.read(len(BODY) - len(got))
        assert got == BODY
        original_read = r.raw._raw.read

        def failing_probe(amt, decode_content=False):
            if amt == 1:
                raise http.client.RemoteDisconnected("drop")
            return original_read(amt, decode_content=decode_content)

        r.raw._raw.read = failing_probe
        assert r.raw.read(50) == b""
        assert f"range=bytes={len(BODY)}-" in server.log[-1]
        s.close()


def test_end_of_body_probe_recovery_full_200_drained():
    # The end probe breaks; the server ignores Range and answers a full 200.
    with LocalServer() as server:
        s, r = open_verified(server)
        got = b""
        while len(got) < len(BODY):
            got += r.raw.read(len(BODY) - len(got))
        original_read = r.raw._raw.read
        first_probe = {"done": False}

        def fail_first_probe(amt, decode_content=False):
            if amt == 1 and not first_probe["done"]:
                first_probe["done"] = True
                raise http.client.RemoteDisconnected("drop")
            return original_read(amt, decode_content=decode_content)

        r.raw._raw.read = fail_first_probe
        original_send = s.send

        def strip_range(prep, **kw):
            if prep.headers.get("Range"):
                del prep.headers["Range"]
            return original_send(prep, **kw)

        s.send = strip_range
        assert r.raw.read(10) == b""  # full 200 skipped, exact EOF confirmed
        s.close()


def test_end_of_body_probe_recovery_full_200_with_extra_fails():
    with LocalServer(BODY + b"x") as server:
        s, r = open_verified(server, size=len(BODY))
        got = b""
        while len(got) < len(BODY):
            got += r.raw.read(len(BODY) - len(got))
        original_read = r.raw._raw.read
        first_probe = {"done": False}

        def fail_first_probe(amt, decode_content=False):
            if amt == 1 and not first_probe["done"]:
                first_probe["done"] = True
                raise http.client.RemoteDisconnected("drop")
            return original_read(amt, decode_content=decode_content)

        r.raw._raw.read = fail_first_probe
        with pytest.raises(ContentIntegrityError):
            r.raw.read(1)
        s.close()


def test_auth_headers_reused_on_recovery():
    with LocalServer(drop_after=20, require_auth="Bearer abc") as server:
        s = requests.Session()
        s.headers["Authorization"] = "Bearer abc"
        r = s.get_verified(
            server.url,
            size=len(BODY),
            block_size=BLOCK,
            sha256_blocks=DIGESTS,
        )
        assert r.content == BODY
        assert all("auth=Bearer abc" in line for line in server.log)
        s.close()


def test_redirect_final_url_used_for_recovery():
    with LocalServer(drop_after=20, redirect_to="/final") as server:
        s = requests.Session()
        r = s.get_verified(
            server.url.replace("/artifact", "/start"),
            size=len(BODY),
            block_size=BLOCK,
            sha256_blocks=DIGESTS,
        )
        assert r.url.endswith("/final")
        assert r.content == BODY
        assert "/final" in server.log[-1]
        s.close()


# --------------------------------------------------------------------------- #
# Hooks, closing and buffering guarantees
# --------------------------------------------------------------------------- #
def test_response_hooks_run_once_on_verified_response():
    def session_hook(resp, **kw):
        session_seen.append(resp)

    def request_hook(resp, **kw):
        request_seen.append(resp)

    session_seen = []
    request_seen = []
    with LocalServer(redirect_to="/final") as server:
        s = requests.Session()
        s.hooks["response"].append(session_hook)
        r = s.get_verified(
            server.url.replace("/artifact", "/start"),
            size=len(BODY),
            block_size=BLOCK,
            sha256_blocks=DIGESTS,
            hooks={"response": [request_hook]},
        )
        assert r.content == BODY
        assert session_seen == [r]
        assert request_seen == [r]
        assert all(getattr(x, "is_verified", False) for x in session_seen)
        s.close()


def test_no_hooks_during_redirect_chain():
    seen = []
    with LocalServer(redirect_to="/final") as server:
        s = requests.Session()
        r = s.get_verified(
            server.url.replace("/artifact", "/start"),
            size=len(BODY),
            block_size=BLOCK,
            sha256_blocks=DIGESTS,
            hooks={"response": [lambda resp, **kw: seen.append(resp)]},
        )
        assert r.content == BODY
        assert seen == [r]  # the 302 intermediate response was not dispatched
        s.close()


def test_close_before_completion_is_sticky():
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.raw.read(8) == BODY[:8]
        r.close()
        with pytest.raises(ContentIntegrityError):
            r.raw.read(10)
        with pytest.raises(ContentIntegrityError):
            r.content
        s.close()


def test_close_after_completion_is_clean():
    with LocalServer() as server:
        s, r = open_verified(server)
        assert r.content == BODY
        r.close()
        assert r.raw.read(3) == b""
        s.close()


def test_context_exit_closes():
    with LocalServer() as server:
        s, r = open_verified(server)
        with r:
            assert r.raw.read(4) == BODY[:4]
        with pytest.raises(ContentIntegrityError):
            r.raw.read(1)
        s.close()


def test_close_during_read_no_bytes_no_recovery():
    event = threading.Event()
    with LocalServer() as server:
        s, r = open_verified(server)
        r.raw.read(BLOCK)
        before = len(server.log)
        original_read = r.raw._raw.read

        def blocking_read(amt, decode_content=False):
            event.wait(2)
            return original_read(amt, decode_content=decode_content)

        def closer():
            r.close()
            event.set()

        r.raw._raw.read = blocking_read
        thread = threading.Thread(target=closer)
        thread.start()
        with pytest.raises(ContentIntegrityError):
            r.raw.read(BLOCK)
        thread.join()
        assert len(server.log) == before
        s.close()


def test_internal_buffering_never_exceeds_two_blocks():
    for amt in (1, BLOCK - 1, BLOCK, BLOCK + 7, 10000):
        with LocalServer() as server:
            s, r = open_verified(server)
            raw = r.raw
            original = raw._raw.read
            observed = []

            def tracked(amount, decode_content=False):
                data = original(amount, decode_content=decode_content)
                observed.append(len(raw._block) + len(raw._prefix) + len(raw._verified))
                return data

            raw._raw.read = tracked
            out = b""
            while True:
                chunk = raw.read(amt)
                if not chunk:
                    break
                out += chunk
            assert out == BODY
            assert max(observed) <= 2 * BLOCK
            s.close()


def test_regular_session_get_is_unaffected():
    with LocalServer() as server:
        s = requests.Session()
        r = s.get(server.url)
        assert r.status_code == 200
        assert r.content == BODY
        s.close()
