"""
requests.auth
~~~~~~~~~~~~~

This module contains the authentication handlers for Requests.
"""

import hashlib
import os
import re
import threading
import time
import warnings
from base64 import b64encode

from ._internal_utils import to_native_string
from .compat import basestring, str, urlparse
from .cookies import extract_cookies_to_jar
from .exceptions import InvalidDigestResponse
from .utils import DEFAULT_PORTS, parse_dict_header

CONTENT_TYPE_FORM_URLENCODED = "application/x-www-form-urlencoded"
CONTENT_TYPE_MULTI_PART = "multipart/form-data"

# Methods allowed when mutual Digest response verification is enabled.
_VERIFIED_DIGEST_METHODS = ("GET", "HEAD")
# Maximum value that can be represented by an eight digit lowercase
# hexadecimal nonce count (nc).
_MAX_NONCE_COUNT = 0xFFFFFFFF


def _sha256_hex(value):
    """SHA-256 of ``value`` (encoded as UTF-8 when textual), lowercase hex."""
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _digest_origin(url):
    """Return the (scheme, host, effective port) origin tuple for ``url``."""
    parsed = urlparse(url)
    port = parsed.port
    if port is None:
        port = DEFAULT_PORTS.get(parsed.scheme.lower())
    return parsed.scheme.lower(), parsed.hostname, port


def _digest_uri(url):
    """Build the Digest request-uri (path plus query) for ``url``."""
    parsed = urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path += f"?{parsed.query}"
    return path


def _split_auth_params(header_value):
    """Split a Digest header value into its comma-separated auth-params.

    Commas inside double-quoted strings (including escaped quotes) are kept
    intact.
    """
    tokens = []
    current = []
    quoted = False
    escaped = False
    for char in header_value:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            current.append(char)
            escaped = True
        elif char == '"':
            current.append(char)
            quoted = not quoted
        elif char == "," and not quoted:
            tokens.append("".join(current))
            current = []
        else:
            current.append(char)
    tokens.append("".join(current))
    return tokens


def _parse_single_dict_header(header_value):
    """Strictly parse one Digest auth-param header line.

    Unlike :func:`requests.utils.parse_dict_header`, this raises on duplicate
    parameter names and on malformed ``name=value`` pairs, so that a server
    cannot smuggle a second value past response verification.
    """
    result = {}
    for token in _split_auth_params(header_value):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise InvalidDigestResponse(
                f"Malformed Digest header parameter: {header_value!r}"
            )
        name, value = token.split("=", 1)
        name = name.strip().lower()
        value = value.strip()
        if not name:
            raise InvalidDigestResponse(
                f"Malformed Digest header parameter: {header_value!r}"
            )
        if value[:1] == value[-1:] == '"':
            value = value[1:-1]
        if name in result:
            raise InvalidDigestResponse(
                f"Duplicate Digest header parameter {name!r} in {header_value!r}"
            )
        result[name] = value
    return result


def _raw_header_values(response, name):
    """Return every received value of header ``name`` without coalescing.

    urllib3 keeps repeated header lines on the raw response; the case
    insensitive :class:`~requests.structures.CaseInsensitiveDict` on the
    Response joins them, which would hide a duplicated field.
    """
    raw = getattr(response, "raw", None)
    headers = getattr(raw, "headers", None)
    if headers is not None and hasattr(headers, "getlist"):
        return list(headers.getlist(name))
    value = response.headers.get(name)
    return [value] if value is not None else []


def _basic_auth_str(username, password):
    """Returns a Basic Auth string."""

    # "I want us to put a big-ol' comment on top of it that
    # says that this behaviour is dumb but we need to preserve
    # it because people are relying on it."
    #    - Lukasa
    #
    # These are here solely to maintain backwards compatibility
    # for things like ints. This will be removed in 3.0.0.
    if not isinstance(username, basestring):
        warnings.warn(
            "Non-string usernames will no longer be supported in Requests "
            "3.0.0. Please convert the object you've passed in ({!r}) to "
            "a string or bytes object in the near future to avoid "
            "problems.".format(username),
            category=DeprecationWarning,
        )
        username = str(username)

    if not isinstance(password, basestring):
        warnings.warn(
            "Non-string passwords will no longer be supported in Requests "
            "3.0.0. Please convert the object you've passed in ({!r}) to "
            "a string or bytes object in the near future to avoid "
            "problems.".format(type(password)),
            category=DeprecationWarning,
        )
        password = str(password)
    # -- End Removal --

    if isinstance(username, str):
        username = username.encode("latin1")

    if isinstance(password, str):
        password = password.encode("latin1")

    authstr = "Basic " + to_native_string(
        b64encode(b":".join((username, password))).strip()
    )

    return authstr


class AuthBase:
    """Base class that all auth implementations derive from"""

    def __call__(self, r):
        raise NotImplementedError("Auth hooks must be callable.")


class HTTPBasicAuth(AuthBase):
    """Attaches HTTP Basic Authentication to the given Request object."""

    def __init__(self, username, password):
        self.username = username
        self.password = password

    def __eq__(self, other):
        return all(
            [
                self.username == getattr(other, "username", None),
                self.password == getattr(other, "password", None),
            ]
        )

    def __ne__(self, other):
        return not self == other

    def __call__(self, r):
        r.headers["Authorization"] = _basic_auth_str(self.username, self.password)
        return r


class HTTPProxyAuth(HTTPBasicAuth):
    """Attaches HTTP Proxy Authentication to a given Request object."""

    def __call__(self, r):
        r.headers["Proxy-Authorization"] = _basic_auth_str(self.username, self.password)
        return r


class HTTPDigestAuth(AuthBase):
    """Attaches HTTP Digest Authentication to the given Request object.

    :param username: Digest username.
    :param password: Digest password.
    :param verify_response: When ``True``, additionally require the server to
        prove it also knows the shared password before the response is handed
        back to the caller. In this mode every hop is first sent without an
        ``Authorization`` header and is only retried once with Digest
        credentials after a compliant ``401`` challenge (``realm`` and
        ``nonce`` present and non-empty, ``algorithm`` equal to ``SHA-256``,
        ``qop`` equal to ``auth``). The authenticated response must carry a
        valid ``Authentication-Info`` header whose ``qop``, ``nc``,
        ``cnonce`` and ``rspauth`` values match the request. Any deviation
        raises :class:`~requests.exceptions.InvalidDigestResponse`. Only
        ``GET`` and ``HEAD`` requests are supported. Defaults to ``False``,
        which preserves the legacy Digest behaviour.
    """

    def __init__(self, username, password, verify_response=False):
        self.username = username
        self.password = password
        self.verify_response = verify_response
        # Keep state in per-thread local storage
        self._thread_local = threading.local()
        if verify_response:
            # Nonce counters are shared across threads and keyed by the
            # (origin, realm, nonce) tuple of the challenge that created them.
            self._nonce_lock = threading.Lock()
            self._nonce_counts = {}

    def init_per_thread_state(self):
        # Ensure state is initialized just once per-thread
        if not hasattr(self._thread_local, "init"):
            self._thread_local.init = True
            self._thread_local.last_nonce = ""
            self._thread_local.nonce_count = 0
            self._thread_local.chal = {}
            self._thread_local.pos = None
            self._thread_local.num_401_calls = None

    def build_digest_header(self, method, url):
        """
        :rtype: str
        """

        realm = self._thread_local.chal["realm"]
        nonce = self._thread_local.chal["nonce"]
        qop = self._thread_local.chal.get("qop")
        algorithm = self._thread_local.chal.get("algorithm")
        opaque = self._thread_local.chal.get("opaque")
        hash_utf8 = None

        if algorithm is None:
            _algorithm = "MD5"
        else:
            _algorithm = algorithm.upper()
        # lambdas assume digest modules are imported at the top level
        if _algorithm == "MD5" or _algorithm == "MD5-SESS":

            def md5_utf8(x):
                if isinstance(x, str):
                    x = x.encode("utf-8")
                return hashlib.md5(x).hexdigest()

            hash_utf8 = md5_utf8
        elif _algorithm == "SHA":

            def sha_utf8(x):
                if isinstance(x, str):
                    x = x.encode("utf-8")
                return hashlib.sha1(x).hexdigest()

            hash_utf8 = sha_utf8
        elif _algorithm == "SHA-256":

            def sha256_utf8(x):
                if isinstance(x, str):
                    x = x.encode("utf-8")
                return hashlib.sha256(x).hexdigest()

            hash_utf8 = sha256_utf8
        elif _algorithm == "SHA-512":

            def sha512_utf8(x):
                if isinstance(x, str):
                    x = x.encode("utf-8")
                return hashlib.sha512(x).hexdigest()

            hash_utf8 = sha512_utf8

        KD = lambda s, d: hash_utf8(f"{s}:{d}")  # noqa:E731

        if hash_utf8 is None:
            return None

        # XXX not implemented yet
        entdig = None
        p_parsed = urlparse(url)
        #: path is request-uri defined in RFC 2616 which should not be empty
        path = p_parsed.path or "/"
        if p_parsed.query:
            path += f"?{p_parsed.query}"

        A1 = f"{self.username}:{realm}:{self.password}"
        A2 = f"{method}:{path}"

        HA1 = hash_utf8(A1)
        HA2 = hash_utf8(A2)

        if nonce == self._thread_local.last_nonce:
            self._thread_local.nonce_count += 1
        else:
            self._thread_local.nonce_count = 1
        ncvalue = f"{self._thread_local.nonce_count:08x}"
        s = str(self._thread_local.nonce_count).encode("utf-8")
        s += nonce.encode("utf-8")
        s += time.ctime().encode("utf-8")
        s += os.urandom(8)

        cnonce = hashlib.sha1(s).hexdigest()[:16]
        if _algorithm == "MD5-SESS":
            HA1 = hash_utf8(f"{HA1}:{nonce}:{cnonce}")

        if not qop:
            respdig = KD(HA1, f"{nonce}:{HA2}")
        elif qop == "auth" or "auth" in qop.split(","):
            noncebit = f"{nonce}:{ncvalue}:{cnonce}:auth:{HA2}"
            respdig = KD(HA1, noncebit)
        else:
            # XXX handle auth-int.
            return None

        self._thread_local.last_nonce = nonce

        # XXX should the partial digests be encoded too?
        base = (
            f'username="{self.username}", realm="{realm}", nonce="{nonce}", '
            f'uri="{path}", response="{respdig}"'
        )
        if opaque:
            base += f', opaque="{opaque}"'
        if algorithm:
            base += f', algorithm="{algorithm}"'
        if entdig:
            base += f', digest="{entdig}"'
        if qop:
            base += f', qop="auth", nc={ncvalue}, cnonce="{cnonce}"'

        return f"Digest {base}"

    def handle_redirect(self, r, **kwargs):
        """Reset num_401_calls counter on redirects."""
        if r.is_redirect:
            self._thread_local.num_401_calls = 1

    # ------------------------------------------------------------------
    # Mutual response verification (``verify_response=True``)
    # ------------------------------------------------------------------

    def _next_nonce_count(self, origin, realm, nonce):
        """Return the next eight digit hex nc for this challenge.

        Counters are shared across threads and start at 1 for every new
        (origin, realm, nonce) combination. They only ever increase; a failed
        attempt does not roll them back. Overflow raises the same exception as
        every other verification failure.
        """
        key = (origin, realm, nonce)
        with self._nonce_lock:
            count = self._nonce_counts.get(key, 0) + 1
            if count > _MAX_NONCE_COUNT:
                raise InvalidDigestResponse(
                    "Digest nonce count (nc) overflow for nonce "
                    f"{nonce!r} in realm {realm!r}"
                )
            self._nonce_counts[key] = count
        return count

    def _make_cnonce(self, nonce, count):
        seed = str(count).encode("utf-8")
        seed += nonce.encode("utf-8")
        seed += time.ctime().encode("utf-8")
        seed += os.urandom(8)
        return hashlib.sha1(seed).hexdigest()[:16]

    def build_verified_digest_header(self, method, url, chal):
        """Build the Digest header for a verified-mode retry.

        Returns a tuple of the header value and the auth parameters that the
        server must echo back in ``Authentication-Info``.
        """
        realm = chal["realm"]
        nonce = chal["nonce"]
        opaque = chal.get("opaque")
        origin = _digest_origin(url)
        count = self._next_nonce_count(origin, realm, nonce)
        ncvalue = f"{count:08x}"
        cnonce = self._make_cnonce(nonce, count)

        uri = _digest_uri(url)
        ha1 = _sha256_hex(f"{self.username}:{realm}:{self.password}")
        ha2 = _sha256_hex(f"{method}:{uri}")
        response = _sha256_hex(
            f"{ha1}:{nonce}:{ncvalue}:{cnonce}:auth:{ha2}"
        )

        base = (
            f'username="{self.username}", realm="{realm}", nonce="{nonce}", '
            f'uri="{uri}", response="{response}", algorithm="SHA-256", '
            f'qop="auth", nc={ncvalue}, cnonce="{cnonce}"'
        )
        if opaque is not None:
            base += f', opaque="{opaque}"'

        auth_info = {
            "qop": "auth",
            "nc": ncvalue,
            "cnonce": cnonce,
            "rspauth": _sha256_hex(
                f"{ha1}:{nonce}:{ncvalue}:{cnonce}:auth:"
                f'{_sha256_hex(f":{uri}")}'
            ),
        }
        return f"Digest {base}", auth_info

    def _parse_challenge(self, response):
        """Validate the 401 challenge and return its parsed parameters."""
        header_lines = _raw_header_values(response, "www-authenticate")
        if len(header_lines) != 1:
            raise InvalidDigestResponse(
                "Expected exactly one WWW-Authenticate header, received "
                f"{len(header_lines)}",
                response=response,
            )
        header = header_lines[0]
        scheme, separator, params = header.partition(" ")
        if not separator or scheme.lower() != "digest":
            raise InvalidDigestResponse(
                f"Unsupported authentication challenge: {header!r}",
                response=response,
            )
        chal = _parse_single_dict_header(params)
        realm = chal.get("realm")
        nonce = chal.get("nonce")
        if not realm or not nonce:
            raise InvalidDigestResponse(
                "Digest challenge is missing a non-empty realm or nonce",
                response=response,
            )
        if chal.get("algorithm", "MD5").upper() != "SHA-256":
            raise InvalidDigestResponse(
                "Digest response verification requires algorithm=SHA-256, "
                f"got {chal.get('algorithm')!r}",
                response=response,
            )
        if chal.get("qop") != "auth":
            raise InvalidDigestResponse(
                "Digest response verification requires qop=auth, "
                f"got {chal.get('qop')!r}",
                response=response,
            )
        return chal

    def _verify_authentication_info(self, response, expected):
        """Validate the Authentication-Info header of an authenticated hop."""
        header_lines = _raw_header_values(response, "authentication-info")
        if len(header_lines) != 1:
            raise InvalidDigestResponse(
                "Expected exactly one Authentication-Info header, received "
                f"{len(header_lines)}",
                response=response,
            )
        info = _parse_single_dict_header(header_lines[0])
        for name in ("qop", "nc", "cnonce", "rspauth"):
            if name not in info:
                raise InvalidDigestResponse(
                    f"Authentication-Info header is missing {name!r}",
                    response=response,
                )
            if info[name] != expected[name]:
                raise InvalidDigestResponse(
                    f"Authentication-Info {name!r} value {info[name]!r} does "
                    f"not match the sent value {expected[name]!r}",
                    response=response,
                )

    def _check_redirect_origin(self, response):
        """Reject redirects whose Location points at another origin.

        Runs on the authenticated response, before Requests is allowed to
        follow the redirect.
        """
        if not response.is_redirect:
            return
        location = response.headers.get("location")
        if location is None:
            return
        target = urlparse(location)
        if target.netloc and _digest_origin(location) != _digest_origin(
            response.request.url
        ):
            raise InvalidDigestResponse(
                "Refusing to follow a cross-origin redirect while Digest "
                "response verification is enabled: "
                f"{response.request.url!r} -> {location!r}",
                response=response,
            )

    def handle_verified_response(self, r, **kwargs):
        """Response hook implementing the verified Digest exchange.

        The hook fires once per hop (response hooks are not re-dispatched for
        the internal retry), so the authenticated retry and every validation
        of its response happen inline here.
        """
        request = r.request

        if r.status_code != 401:
            # The first response of every hop has to be an anonymous
            # challenge; anything else means the peer never proved anything.
            r.close()
            raise InvalidDigestResponse(
                "Server answered without issuing a Digest challenge",
                response=r,
            )

        try:
            chal = self._parse_challenge(r)
        except InvalidDigestResponse:
            r.close()
            raise

        # Consume content and release the original connection to allow the
        # authenticated retry to reuse it. The verified response returned to
        # the caller is never read here, so streamed bodies stay streamed.
        r.content
        r.close()

        if self._thread_local.pos is not None:
            # Rewind the file position indicator of the body to where
            # it was to resend the request.
            request.body.seek(self._thread_local.pos)

        prep = request.copy()
        extract_cookies_to_jar(prep._cookies, request, r.raw)
        prep.prepare_cookies(prep._cookies)

        header, auth_info = self.build_verified_digest_header(
            prep.method, prep.url, chal
        )
        prep.headers["Authorization"] = header

        retry = r.connection.send(prep, **kwargs)
        # The anonymous challenge is internal; do not expose it through
        # history, cookies or the caller's response hooks.
        retry.request = prep

        try:
            if retry.status_code == 401:
                # Only one authenticated retry is permitted per hop.
                raise InvalidDigestResponse(
                    "Digest authentication was rejected by the server",
                    response=retry,
                )
            self._verify_authentication_info(retry, auth_info)
            self._check_redirect_origin(retry)
        except InvalidDigestResponse:
            retry.close()
            raise
        return retry

    def handle_401(self, r, **kwargs):
        """
        Takes the given response and tries digest-auth, if needed.

        :rtype: requests.Response
        """

        # If response is not 4xx, do not auth
        # See https://github.com/psf/requests/issues/3772
        if not 400 <= r.status_code < 500:
            self._thread_local.num_401_calls = 1
            return r

        if self._thread_local.pos is not None:
            # Rewind the file position indicator of the body to where
            # it was to resend the request.
            r.request.body.seek(self._thread_local.pos)
        s_auth = r.headers.get("www-authenticate", "")

        if "digest" in s_auth.lower() and self._thread_local.num_401_calls < 2:
            self._thread_local.num_401_calls += 1
            pat = re.compile(r"digest ", flags=re.IGNORECASE)
            self._thread_local.chal = parse_dict_header(pat.sub("", s_auth, count=1))

            # Consume content and release the original connection
            # to allow our new request to reuse the same one.
            r.content
            r.close()
            prep = r.request.copy()
            extract_cookies_to_jar(prep._cookies, r.request, r.raw)
            prep.prepare_cookies(prep._cookies)

            prep.headers["Authorization"] = self.build_digest_header(
                prep.method, prep.url
            )
            _r = r.connection.send(prep, **kwargs)
            _r.history.append(r)
            _r.request = prep

            return _r

        self._thread_local.num_401_calls = 1
        return r

    def __call__(self, r):
        # Initialize per-thread state, if needed
        self.init_per_thread_state()

        if self.verify_response:
            if r.method not in _VERIFIED_DIGEST_METHODS:
                raise ValueError(
                    "Digest response verification only supports "
                    f"{', '.join(_VERIFIED_DIGEST_METHODS)} requests, got "
                    f"{r.method}"
                )
            # Each hop starts without credentials; the response hook performs
            # the challenge/response exchange.
            r.headers.pop("Authorization", None)
            try:
                self._thread_local.pos = r.body.tell()
            except AttributeError:
                self._thread_local.pos = None
            r.register_hook("response", self.handle_verified_response)
            return r

        # If we have a saved nonce, skip the 401
        if self._thread_local.last_nonce:
            r.headers["Authorization"] = self.build_digest_header(r.method, r.url)
        try:
            self._thread_local.pos = r.body.tell()
        except AttributeError:
            # In the case of HTTPDigestAuth being reused and the body of
            # the previous request was a file-like object, pos has the
            # file position of the previous body. Ensure it's set to
            # None.
            self._thread_local.pos = None
        r.register_hook("response", self.handle_401)
        r.register_hook("response", self.handle_redirect)
        self._thread_local.num_401_calls = 1

        return r

    def __eq__(self, other):
        return all(
            [
                self.username == getattr(other, "username", None),
                self.password == getattr(other, "password", None),
                self.verify_response
                == getattr(other, "verify_response", False),
            ]
        )

    def __ne__(self, other):
        return not self == other
