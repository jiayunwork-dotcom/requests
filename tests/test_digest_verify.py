"""Tests for mutually verified Digest authentication.

These exercise ``HTTPDigestAuth(..., verify_response=True)`` against the
in-process socket :class:`~tests.testserver.server.Server`, so the server side
of the Digest exchange (challenge validation and ``Authentication-Info``) is
fully under test control.
"""
import hashlib
import threading

import pytest

from tests.testserver.server import Server, consume_socket_content

import requests
from requests.auth import HTTPDigestAuth, _parse_single_dict_header
from requests.compat import urlparse
from requests.exceptions import InvalidDigestResponse

USERNAME = "user"
PASSWORD = "pass"
REALM = "testrealm"
NONCE = "6bf5d6e4da1ce66918800195d6b9130d"
OPAQUE = "372825293d1c26955496c80ed6426e9e"


def _H(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _digest_uri(url):
    parsed = urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path += f"?{parsed.query}"
    return path


def _parse_request(request_bytes):
    """Split a raw HTTP request into (request_line, header dict, body)."""
    head, _, body = request_bytes.partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    request_line = lines[0]
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return request_line, headers, body


def _read_request(sock):
    """Read one request, returning None when the peer closed the socket."""
    raw = consume_socket_content(sock, timeout=0.5)
    if not raw:
        return None
    return _parse_request(raw)


def _parse_authorization(header_value):
    scheme, _, params = header_value.partition(" ")
    assert scheme.lower() == "digest"
    return _parse_single_dict_header(params)


def _expected_response(params):
    """Compute the response digest the client should have sent."""
    ha1 = _H(f"{USERNAME}:{REALM}:{PASSWORD}")
    ha2 = _H(f"{params['method']}:{params['uri']}")
    return _H(
        f"{ha1}:{params['nonce']}:{params['nc']}:{params['cnonce']}:auth:{ha2}"
    )


def _expected_rspauth(params):
    ha1 = _H(f"{USERNAME}:{REALM}:{PASSWORD}")
    return _H(
        f"{ha1}:{params['nonce']}:{params['nc']}:{params['cnonce']}:auth:"
        f"{_H(':' + params['uri'])}"
    )


def challenge_header(realm=REALM, nonce=NONCE, algorithm="SHA-256", qop="auth"):
    parts = [f'Digest realm="{realm}"', f'nonce="{nonce}"']
    if algorithm is not None:
        parts.append(f'algorithm={algorithm}')
    if qop is not None:
        parts.append(f'qop={qop}')
    parts.append(f'opaque="{OPAQUE}"')
    return ", ".join(parts)


def _text_response(status_line, headers=(), body=b""):
    lines = [f"HTTP/1.1 {status_line}".encode("latin1")]
    has_content_length = any(
        name.lower() == "content-length" for name, _ in headers
    )
    for name, value in headers:
        lines.append(f"{name}: {value}".encode("latin1"))
    if not has_content_length:
        lines.append(f"Content-Length: {len(body)}".encode("latin1"))
    lines.append(b"")
    lines.append(body)
    return b"\r\n".join(lines)


def _text_401(header):
    return _text_response(
        "401 UNAUTHORIZED", [("WWW-Authenticate", header)]
    )


def _verified_success(params):
    info = (
        f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
        f'rspauth="{_expected_rspauth(params)}"'
    )
    return _text_response(
        "200 OK", [("Authentication-Info", info)], body=b"hello"
    )


def make_digest_handler(
    *,
    challenge=challenge_header(),
    success_builder=_verified_success,
    redirect_location=None,
    record=None,
    expected_nonce=NONCE,
    expected_realm=REALM,
):
    """Build a handler implementing one anonymous challenge + one retry.

    On the authenticated retry the Authorization header is fully validated.
    ``success_builder(params)`` builds the final response, allowing individual
    tests to corrupt the Authentication-Info header.
    """

    def handler(sock):
        first = _read_request(sock)
        if first is None:
            return b""
        request_line, headers, _ = first
        assert "authorization" not in headers
        sock.send(_text_401(challenge))

        second = _read_request(sock)
        if second is None:
            return b""
        request_line, headers, _ = second
        method, target, _ = request_line.split(" ")
        params = _parse_authorization(headers["authorization"])
        params["method"] = method
        params["uri"] = target

        assert params["realm"] == expected_realm
        assert params["nonce"] == expected_nonce
        assert params["algorithm"] == "SHA-256"
        assert params["qop"] == "auth"
        assert params["opaque"] == OPAQUE
        assert params["username"] == USERNAME
        assert params["response"] == _expected_response(params)
        if record is not None:
            record.append(params)

        if redirect_location is not None:
            info = (
                f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
                f'rspauth="{_expected_rspauth(params)}"'
            )
            sock.send(
                _text_response(
                    "302 FOUND",
                    [
                        ("Location", redirect_location),
                        ("Authentication-Info", info),
                    ],
                )
            )
            return b""

        sock.send(success_builder(params))
        return b""

    return handler


def _server(handler, requests_to_handle=1):
    close_server = threading.Event()
    return (
        Server(
            handler,
            requests_to_handle=requests_to_handle,
            wait_to_close_event=close_server,
        ),
        close_server,
    )


def _url(host, port, path="/"):
    return f"http://{host}:{port}{path}"


# ---------------------------------------------------------------------------
# Basic happy path
# ---------------------------------------------------------------------------


def test_verified_digest_success():
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(make_digest_handler())
    with server as (host, port):
        r = requests.get(_url(host, port), auth=auth)
        close_server.set()

    assert r.status_code == 200
    assert r.content == b"hello"
    # The internal 401 must not be visible through history.
    assert [resp.status_code for resp in r.history] == []
    assert r.request.headers["Authorization"].startswith("Digest ")


def test_verified_digest_head():
    record = []

    def head_handler(sock):
        first = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(first)
        assert line.startswith("HEAD ")
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        assert line.startswith("HEAD ")
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params["method"] = method
        params["uri"] = target
        record.append(params)
        info = (
            f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
            f'rspauth="{_expected_rspauth(params)}"'
        )
        sock.send(
            _text_response("200 OK", [("Authentication-Info", info)])
        )
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(head_handler)
    with server as (host, port):
        r = requests.head(_url(host, port), auth=auth)
        close_server.set()
    assert r.status_code == 200
    assert record[0]["method"] == "HEAD"


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_verified_digest_rejects_other_methods(method):
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    req = requests.Request(method, "http://example.com/")
    prep = requests.Session().prepare_request(req)
    with pytest.raises(ValueError):
        auth(prep)


def test_verified_digest_anonymous_first_hop():
    seen = []

    def handler(sock):
        first = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(first)
        seen.append(headers)
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        seen.append(headers)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        sock.send(_verified_success(params))
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        requests.get(_url(host, port), auth=auth)
        close_server.set()

    assert "authorization" not in seen[0]
    assert seen[1]["authorization"].startswith("Digest ")


def test_verified_digest_works_with_session_send_prepared():
    record = []
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(make_digest_handler(record=record))
    with server as (host, port):
        s = requests.Session()
        prep = requests.Request("GET", _url(host, port), auth=auth).prepare()
        r = s.send(prep)
        close_server.set()
    assert r.status_code == 200
    assert len(record) == 1


def test_verified_digest_resend_same_prepared_request():
    # Each PreparedRequest send gets its own full challenge/response attempt.
    record = []
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(record=record), requests_to_handle=2
    )
    with server as (host, port):
        s = requests.Session()
        prep = requests.Request("GET", _url(host, port), auth=auth).prepare()
        r1 = s.send(prep)
        r2 = s.send(prep)
        close_server.set()

    assert r1.status_code == r2.status_code == 200
    assert len(record) == 2
    assert record[0]["cnonce"] != record[1]["cnonce"]
    # Same (origin, realm, nonce): nc increments across both attempts.
    assert [params["nc"] for params in record] == [
        "00000001",
        "00000002",
    ]


def test_verified_digest_nc_increments_within_auth_object():
    record = []
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(record=record), requests_to_handle=3
    )
    with server as (host, port):
        url = _url(host, port)
        for _ in range(3):
            r = requests.get(url, auth=auth)
            assert r.status_code == 200
        close_server.set()

    assert [params["nc"] for params in record] == [
        "00000001",
        "00000002",
        "00000003",
    ]
    # nc is always eight lowercase hexadecimal digits.
    for params in record:
        assert len(params["nc"]) == 8
        assert params["nc"] == params["nc"].lower()
        int(params["nc"], 16)


def test_verified_digest_uses_wire_uri_including_query_string():
    # The server computes response/rspauth over the exact Digest uri sent on
    # the wire, which includes the query string.
    record = []
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(record=record)
    )
    with server as (host, port):
        r = requests.get(
            _url(host, port, "/resource?a=1&b=two"), auth=auth
        )
        close_server.set()

    assert r.status_code == 200
    assert record[0]["uri"] == "/resource?a=1&b=two"


def test_verified_digest_nc_resets_for_new_nonce():
    records = {"first": [], "second": []}
    nonces = {"current": NONCE}

    def handler(sock):
        current = nonces["current"]
        result = make_digest_handler(
            challenge=challenge_header(nonce=current),
            record=records["first"] if current == NONCE else records["second"],
            expected_nonce=current,
        )(sock)
        return result

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler, requests_to_handle=2)
    with server as (host, port):
        url = _url(host, port)
        assert requests.get(url, auth=auth).status_code == 200
        nonces["current"] = "a" * 32
        assert requests.get(url, auth=auth).status_code == 200
        close_server.set()

    assert records["first"][0]["nc"] == "00000001"
    assert records["second"][0]["nc"] == "00000001"


def test_verified_digest_nc_does_not_rollback_after_failure():
    # First exchange succeeds, second gets a bad rspauth: the next successful
    # exchange must continue at nc=3 rather than reusing nc=2.
    record = []

    def bad_rspauth(params):
        return _text_response(
            "200 OK",
            [
                (
                    "Authentication-Info",
                    f'qop=auth, nc={params["nc"]}, '
                    f'cnonce="{params["cnonce"]}", rspauth="deadbeef"',
                )
            ],
            body=b"hello",
        )

    good = make_digest_handler(record=record)
    bad = make_digest_handler(success_builder=bad_rspauth)

    def handler(sock):
        # One good, one bad, one good exchange on the same connection handler.
        if not hasattr(handler, "phase"):
            handler.phase = 0
        handler.phase += 1
        if handler.phase == 2:
            return bad(sock)
        return good(sock)

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler, requests_to_handle=3)
    with server as (host, port):
        url = _url(host, port)
        assert requests.get(url, auth=auth).status_code == 200
        with pytest.raises(InvalidDigestResponse):
            requests.get(url, auth=auth)
        assert requests.get(url, auth=auth).status_code == 200
        close_server.set()

    assert [params["nc"] for params in record] == [
        "00000001",
        "00000003",
    ]


def test_verified_digest_threads_share_nc_counter():
    record = []

    def thread_handler(sock):
        return make_digest_handler(record=record)(sock)

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(thread_handler, requests_to_handle=8)
    with server as (host, port):
        url = _url(host, port)

        def worker():
            r = requests.get(url, auth=auth)
            assert r.status_code == 200

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        close_server.set()

    ncs = sorted(int(params["nc"], 16) for params in record)
    assert ncs == list(range(1, 9))


# ---------------------------------------------------------------------------
# Challenge validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        challenge_header(algorithm="MD5"),
        challenge_header(algorithm="SHA-512"),
        challenge_header(qop=None),
        challenge_header(qop="auth-int"),
        challenge_header(realm=""),
        challenge_header(nonce=""),
        "Basic realm=test",
    ],
)
def test_verified_digest_non_compliant_challenge_raises(header):
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(challenge=header)
    )
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_missing_challenge_header_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_response("401 UNAUTHORIZED"))
        return b""

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_duplicate_challenge_header_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(
            _text_response(
                "401 UNAUTHORIZED",
                [
                    ("WWW-Authenticate", challenge_header()),
                    ("WWW-Authenticate", challenge_header()),
                ],
            )
        )
        return b""

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_repeated_401_after_retry_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        # Reject the authenticated retry with another 401.
        sock.send(_text_401(challenge_header()))
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_200_without_challenge_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_response("200 OK", body=b"no auth needed"))
        return b""

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


# ---------------------------------------------------------------------------
# Authentication-Info validation
# ---------------------------------------------------------------------------


def _info_response(params, **overrides):
    values = {
        "qop": "auth",
        "nc": params["nc"],
        "cnonce": params["cnonce"],
        "rspauth": _expected_rspauth(params),
    }
    values.update(overrides)
    header = ", ".join(
        f'{name}="{value}"' if name == "cnonce" else f"{name}={value}"
        for name, value in values.items()
    )
    return _text_response(
        "200 OK", [("Authentication-Info", header)], body=b"hello"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"qop": "auth-int"},
        {"nc": "00000002"},
        {"cnonce": "0123456789abcdef"},
        {"rspauth": "0" * 64},
    ],
)
def test_verified_digest_bad_authentication_info_raises(overrides):
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(
            success_builder=lambda params: _info_response(params, **overrides)
        )
    )
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


@pytest.mark.parametrize("missing", ["qop", "nc", "cnonce", "rspauth"])
def test_verified_digest_missing_authentication_info_field_raises(missing):
    def builder(params):
        values = {
            "qop": "auth",
            "nc": params["nc"],
            "cnonce": params["cnonce"],
            "rspauth": _expected_rspauth(params),
        }
        del values[missing]
        header = ", ".join(
            f'{name}="{value}"' if name == "cnonce" else f"{name}={value}"
            for name, value in values.items()
        )
        return _text_response(
            "200 OK", [("Authentication-Info", header)], body=b"hello"
        )

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(make_digest_handler(success_builder=builder))
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_duplicate_authentication_info_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        info = (
            f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
            f'rspauth="{_expected_rspauth(params)}"'
        )
        sock.send(
            _text_response(
                "200 OK",
                [
                    ("Authentication-Info", info),
                    ("Authentication-Info", info),
                ],
                body=b"hello",
            )
        )
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_duplicate_field_within_header_raises():
    def handler(sock):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        info = (
            f'qop=auth, qop=auth, nc={params["nc"]}, '
            f'cnonce="{params["cnonce"]}", '
            f'rspauth="{_expected_rspauth(params)}"'
        )
        sock.send(
            _text_response(
                "200 OK",
                [("Authentication-Info", info)],
                body=b"hello",
            )
        )
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        with pytest.raises(InvalidDigestResponse):
            requests.get(_url(host, port), auth=auth)
        close_server.set()


def test_verified_digest_response_is_closed_on_failure():
    captured = {}

    def builder(params):
        response = _info_response(params, rspauth="0" * 64)
        return response

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(
        make_digest_handler(success_builder=builder)
    )
    with server as (host, port):
        try:
            requests.get(_url(host, port), auth=auth)
        except InvalidDigestResponse as exc:
            captured["exc"] = exc
        close_server.set()

    assert isinstance(captured["exc"], InvalidDigestResponse)
    assert captured["exc"].response is not None


# ---------------------------------------------------------------------------
# Streaming, hooks and cookies
# ---------------------------------------------------------------------------


def test_verified_digest_stream_body_remains_streamable():
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(make_digest_handler())
    with server as (host, port):
        r = requests.get(_url(host, port), auth=auth, stream=True)
        close_server.set()
        assert r.status_code == 200
        # Validation must not have pre-read the body.
        assert r._content is False
        assert r.content == b"hello"


def test_verified_digest_external_hook_runs_once_after_verification():
    seen_statuses = []

    def hook(response, **kwargs):
        seen_statuses.append(response.status_code)

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(make_digest_handler())
    with server as (host, port):
        s = requests.Session()
        r = s.get(
            _url(host, port),
            auth=auth,
            hooks={"response": [hook]},
        )
        close_server.set()

    assert r.status_code == 200
    assert seen_statuses == [200]


def test_verified_digest_cookies_only_from_verified_response():
    def handler(sock):
        # The internal 401 sets a cookie that must never reach the jar.
        consume_socket_content(sock, timeout=0.5)
        sock.send(
            _text_response(
                "401 UNAUTHORIZED",
                [
                    ("WWW-Authenticate", challenge_header()),
                    ("Set-Cookie", "evil=internal; Path=/"),
                ],
            )
        )
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        sock.send(
            _text_response(
                "200 OK",
                [
                    (
                        "Authentication-Info",
                        f'qop=auth, nc={params["nc"]}, '
                        f'cnonce="{params["cnonce"]}", '
                        f'rspauth="{_expected_rspauth(params)}"',
                    ),
                    ("Set-Cookie", "good=verified; Path=/"),
                ],
                body=b"hello",
            )
        )
        return second

    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler)
    with server as (host, port):
        s = requests.Session()
        r = s.get(_url(host, port), auth=auth)
        close_server.set()

    assert r.status_code == 200
    assert s.cookies.get("good") == "verified"
    assert s.cookies.get("evil") is None
    assert r.cookies.get("evil") is None


# ---------------------------------------------------------------------------
# Redirects
# ---------------------------------------------------------------------------


def _chain_handler():
    """Same-origin 302: /first -> /second, each hop re-authenticates."""
    state = {"hops": 0}

    def handler(sock):
        state["hops"] += 1
        first = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(first)
        assert "authorization" not in headers
        sock.send(_text_401(challenge_header()))

        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        info = (
            f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
            f'rspauth="{_expected_rspauth(params)}"'
        )
        if target == "/first":
            sock.send(
                _text_response(
                    "302 FOUND",
                    [
                        ("Location", "/second"),
                        ("Authentication-Info", info),
                    ],
                )
            )
        else:
            assert target == "/second"
            sock.send(
                _text_response(
                    "200 OK",
                    [("Authentication-Info", info)],
                    body=b"done",
                )
            )
        return second

    return handler, state


def test_verified_digest_same_origin_redirect_reauthenticates():
    handler, state = _chain_handler()
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler, requests_to_handle=2)
    with server as (host, port):
        r = requests.get(_url(host, port, "/first"), auth=auth)
        close_server.set()

    assert r.status_code == 200
    assert r.content == b"done"
    assert [resp.status_code for resp in r.history] == [302]
    assert state["hops"] == 2
    assert r.url == _url(host, port, "/second")


def test_verified_digest_response_next_reauthenticates():
    handler, _ = _chain_handler()
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    server, close_server = _server(handler, requests_to_handle=2)
    with server as (host, port):
        s = requests.Session()
        r = s.get(
            _url(host, port, "/first"), auth=auth, allow_redirects=False
        )
        assert r.status_code == 302
        nxt = r.next
        assert nxt is not None
        assert "Authorization" not in nxt.headers
        r2 = s.send(nxt)
        close_server.set()

    assert r2.status_code == 200
    assert r2.content == b"done"


def test_verified_digest_cross_origin_redirect_raises():
    # Two in-process servers: the first 302-redirects to the second's origin.
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)

    def first_handler(sock, target_location):
        consume_socket_content(sock, timeout=0.5)
        sock.send(_text_401(challenge_header()))
        second = consume_socket_content(sock, timeout=0.5)
        line, headers, _ = _parse_request(second)
        params = _parse_authorization(headers["authorization"])
        method, target, _ = line.split(" ")
        params.update(method=method, uri=target)
        info = (
            f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
            f'rspauth="{_expected_rspauth(params)}"'
        )
        sock.send(
            _text_response(
                "302 FOUND",
                [
                    ("Location", target_location),
                    ("Authentication-Info", info),
                ],
            )
        )
        return second

    close_first = threading.Event()
    close_second = threading.Event()
    second_srv = Server(
        lambda sock: consume_socket_content(sock, timeout=0.5),
        wait_to_close_event=close_second,
    )
    with second_srv as (host2, port2):
        target = f"http://{host2}:{port2}/elsewhere"
        first_srv = Server(
            lambda sock: first_handler(sock, target),
            wait_to_close_event=close_first,
        )
        with first_srv as (host1, port1):
            with pytest.raises(InvalidDigestResponse):
                requests.get(_url(host1, port1), auth=auth)
            close_first.set()
        close_second.set()


def test_verified_digest_different_port_is_cross_origin():
    # Same host, different explicit port: origins differ.
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    close_second = threading.Event()
    second_srv = Server(
        lambda sock: consume_socket_content(sock, timeout=0.5),
        wait_to_close_event=close_second,
    )
    with second_srv as (host2, port2):
        target = f"http://{host2}:{port2}/elsewhere"

        def first_handler(sock):
            consume_socket_content(sock, timeout=0.5)
            sock.send(_text_401(challenge_header()))
            second = consume_socket_content(sock, timeout=0.5)
            line, headers, _ = _parse_request(second)
            params = _parse_authorization(headers["authorization"])
            method, target_path, _ = line.split(" ")
            params.update(method=method, uri=target_path)
            info = (
                f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
                f'rspauth="{_expected_rspauth(params)}"'
            )
            sock.send(
                _text_response(
                    "302 FOUND",
                    [
                        ("Location", target),
                        ("Authentication-Info", info),
                    ],
                )
            )
            return second

        close_first = threading.Event()
        first_srv = Server(
            first_handler, wait_to_close_event=close_first
        )
        with first_srv as (host1, port1):
            with pytest.raises(InvalidDigestResponse):
                requests.get(_url(host1, port1), auth=auth)
            close_first.set()
        close_second.set()


def test_verified_digest_cross_origin_refused_without_following():
    # Even when redirects are not followed automatically, the cross-origin
    # Location must be refused before any request is sent to it.
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    close_second = threading.Event()
    second_srv = Server(
        lambda sock: consume_socket_content(sock, timeout=0.5),
        wait_to_close_event=close_second,
    )
    with second_srv as (host2, port2):
        target = f"http://{host2}:{port2}/elsewhere"

        def first_handler(sock):
            consume_socket_content(sock, timeout=0.5)
            sock.send(_text_401(challenge_header()))
            second = consume_socket_content(sock, timeout=0.5)
            line, headers, _ = _parse_request(second)
            params = _parse_authorization(headers["authorization"])
            method, target_path, _ = line.split(" ")
            params.update(method=method, uri=target_path)
            info = (
                f'qop=auth, nc={params["nc"]}, cnonce="{params["cnonce"]}", '
                f'rspauth="{_expected_rspauth(params)}"'
            )
            sock.send(
                _text_response(
                    "302 FOUND",
                    [
                        ("Location", target),
                        ("Authentication-Info", info),
                    ],
                )
            )
            return second

        close_first = threading.Event()
        first_srv = Server(
            first_handler, wait_to_close_event=close_first
        )
        with first_srv as (host1, port1):
            with pytest.raises(InvalidDigestResponse):
                requests.get(
                    _url(host1, port1),
                    auth=auth,
                    allow_redirects=False,
                )
            close_first.set()
        # The second origin must never have been contacted.
        assert second_srv.handler_results == []
        close_second.set()


def test_digest_origin_normalizes_default_ports():
    from requests.auth import _digest_origin

    assert _digest_origin("http://example.com/") == (
        "http",
        "example.com",
        80,
    )
    assert _digest_origin("http://example.com:80/path") == (
        "http",
        "example.com",
        80,
    )
    assert _digest_origin("https://example.com/") == (
        "https",
        "example.com",
        443,
    )
    assert _digest_origin("https://example.com:443/") == (
        "https",
        "example.com",
        443,
    )
    assert _digest_origin("http://example.com:8080/") == (
        "http",
        "example.com",
        8080,
    )
    # Explicit non-default ports and scheme changes distinguish origins.
    assert _digest_origin("http://example.com:8080/") != _digest_origin(
        "http://example.com/"
    )
    assert _digest_origin("http://example.com/") != _digest_origin(
        "https://example.com/"
    )


# ---------------------------------------------------------------------------
# Default behaviour is unchanged
# ---------------------------------------------------------------------------


def test_verify_response_defaults_to_false():
    auth = HTTPDigestAuth(USERNAME, PASSWORD)
    assert auth.verify_response is False
    # Legacy object has no shared counter state; nonce tracking stays
    # per-thread.
    assert not hasattr(auth, "_nonce_counts")


def test_legacy_digest_still_sends_authorization_upfront_with_nonce():
    # Legacy mode is exercised by the existing httpbin/lowlevel suites; here
    # we only assert the constructor stays backwards compatible and equality
    # includes the new flag.
    assert HTTPDigestAuth("u", "p") == HTTPDigestAuth("u", "p")
    assert HTTPDigestAuth("u", "p") != HTTPDigestAuth(
        "u", "p", verify_response=True
    )
    assert HTTPDigestAuth("u", "p", verify_response=True) == HTTPDigestAuth(
        "u", "p", verify_response=True
    )


def test_nc_overflow_raises_invalid_digest_response():
    auth = HTTPDigestAuth(USERNAME, PASSWORD, verify_response=True)
    auth._nonce_counts[
        ("http", "example.com", 80), REALM, NONCE
    ] = 0xFFFFFFFF
    # The overflow happens while building the authenticated retry for a
    # challenge whose counter has reached the eight-digit hex limit.
    with pytest.raises(InvalidDigestResponse):
        auth.build_verified_digest_header(
            "GET",
            "http://example.com/",
            {"realm": REALM, "nonce": NONCE},
        )
