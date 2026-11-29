"""Let browser clients read the server's answers (CORS).

A browser hands a page or an extension the answer to a request it made to
another origin only when the server names that origin in its reply. Without
that the request still runs, and the answer is thrown away. `cors_origins`
says who is named: `local` (the default) is browser extensions and pages
served from this machine, `*` is any website, `off` is nobody, and anything
else is one exact origin such as https://app.example.com. Several can be
given, separated by commas.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse, Response

DEFAULT = "local"
WORDS = ("local", "*", "off")
EXTENSIONS = ("chrome-extension", "moz-extension", "safari-web-extension")
THIS_MACHINE = ("localhost", "127.0.0.1", "::1")
METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
PREFLIGHT_AGE_S = "600"
REFUSED = ("this origin may not use the server from a browser; "
           "allow it with `mlxh config cors_origins`")


def entries(setting):
    return [entry.strip().rstrip("/").lower() for entry in str(setting).split(",")
            if entry.strip()]


def checked(setting):
    """The setting as it is stored; ValueError names an entry that is not an origin."""
    for entry in entries(setting):
        parts = urlsplit(entry)
        if entry not in WORDS and (not parts.scheme or not parts.netloc or parts.path
                                   or parts.query or parts.fragment):
            raise ValueError(entry)
    return ",".join(entries(setting)) or "off"


def _local(origin):
    try:
        parts = urlsplit(origin)
        host = parts.hostname
    except ValueError:
        return False
    return parts.scheme in EXTENSIONS or (
        parts.scheme in ("http", "https") and host in THIS_MACHINE)


def allowed(origin, setting):
    """Whether a browser client at `origin` may read the server's answers."""
    named = entries(setting)
    origin = origin.lower()
    return "*" in named or origin in named or ("local" in named and _local(origin))


def _name(headers, origin):
    headers["Access-Control-Allow-Origin"] = origin
    # a worker behind the manager may have answered the same question already
    if "origin" not in headers.get("vary", "").lower():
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

        async def named(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                _name(MutableHeaders(scope=message), origin)
            await send(message)

        await self.app(scope, receive, named)
