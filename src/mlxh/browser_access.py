"""Let browser clients read the server's answers (CORS).

A browser hands a page or an extension the answer to a request it made to
another origin only when the server names that origin in its reply. Without
that the request still runs, and the answer is thrown away. `cors_origins`
says who is named: `local` (the default) is browser extensions and pages
served from this machine, `*` is any website, and anything else is one exact
origin such as https://app.example.com. Several can be given, separated by
commas. `off` is nobody, whatever else is given.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse, Response

DEFAULT = "local"
WORDS = ("local", "*", "off")
EXTENSIONS = ("chrome-extension", "moz-extension", "safari-web-extension")
THIS_MACHINE = ("localhost", "127.0.0.1", "::1")
DEFAULT_PORTS = {"http": 80, "https": 443}
METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
PREFLIGHT_AGE_S = "600"
REFUSED = ("this origin may not use the server from a browser; allow it with "
           "`mlxh config cors_origins` and restart the server")


def entries(setting):
    return [entry.strip().rstrip("/").lower() for entry in str(setting).split(",")
            if entry.strip()]


def _split(origin):
    """The parts of an origin as a browser writes one; ValueError for anything else."""
    if "*" in origin or any(char <= " " for char in origin):
        raise ValueError(origin)
    parts = urlsplit(origin)
    if (not parts.scheme or not parts.hostname or "@" in parts.netloc or parts.path
            or parts.query or parts.fragment or parts.netloc.endswith(":")):
        raise ValueError(origin)
    return parts.scheme, parts.hostname, parts.port  # .port refuses one that is not a number


def _written(entry):
    """An origin of the setting as a browser sends it: without its scheme's own port."""
    scheme, _host, port = _split(entry)
    usual = DEFAULT_PORTS.get(scheme)
    return entry.removesuffix(f":{usual}") if usual and port == usual else entry


def checked(setting):
    """The setting as it is stored; ValueError names an entry that is not an origin."""
    named = [entry if entry in WORDS else _written(entry) for entry in entries(setting)]
    return ",".join(named) or "off"


def _local(origin):
    try:
        scheme, host, _port = _split(origin)
    except ValueError:
        return False
    # every name under .localhost is this machine: browsers do not look it up
    here = host in THIS_MACHINE or host.endswith(".localhost")
    return scheme in EXTENSIONS or (scheme in ("http", "https") and here)


def allowed(origin, setting):
    """Whether a browser client at `origin` may read the server's answers."""
    named = entries(setting)
    origin = origin.lower()
    if "off" in named or origin in WORDS:
        return False
    return "*" in named or origin in named or ("local" in named and _local(origin))


def _name(headers, origin):
    headers["Access-Control-Allow-Origin"] = origin
    # a worker behind the manager may have answered the same question already
    if "origin" not in [name.strip().lower() for name in headers.get("vary", "").split(",")]:
        headers.add_vary_header("Origin")


def _preflight(asked, origin):
    """The answer to a browser asking, before a request, whether it may send it."""
    headers = MutableHeaders({"Access-Control-Allow-Methods": METHODS,
                              "Access-Control-Max-Age": PREFLIGHT_AGE_S})
    _name(headers, origin)
    if asked.get("access-control-request-headers"):
        headers["Access-Control-Allow-Headers"] = asked["access-control-request-headers"]
    if asked.get("access-control-request-private-network") == "true":
        headers["Access-Control-Allow-Private-Network"] = "true"
    return Response(status_code=204, headers=dict(headers))


class BrowserAccess:
    """Name the browser origins that may read this server's answers."""

    def __init__(self, app, setting):
        self.app, self.setting = app, setting  # setting(): the cors_origins of the moment

    async def __call__(self, scope, receive, send):
        asked = Headers(scope=scope) if scope["type"] == "http" else {}
        origin = asked.get("origin")
        if origin is None:  # not a browser asking from somewhere else
            return await self.app(scope, receive, send)
        welcome = allowed(origin, self.setting())
        if scope["method"] == "OPTIONS" and "access-control-request-method" in asked:
            answer = _preflight(asked, origin) if welcome else JSONResponse(
                {"detail": REFUSED}, 403)
            return await answer(scope, receive, send)
        if not welcome:
            return await self.app(scope, receive, send)

        started = False

        async def named(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message.setdefault("headers", [])
                _name(MutableHeaders(scope=message), origin)
            await send(message)

        try:
            await self.app(scope, receive, named)
        except Exception:
            # the server's own answer to a crash is written outside this
            # middleware, without the origin: the page would see no answer at all
            if not started:
                await JSONResponse({"detail": "Internal Server Error"}, 500)(
                    scope, receive, named)
            raise
