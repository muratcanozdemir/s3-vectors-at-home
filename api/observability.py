"""Per-request metrics, access log and request ids (ASGI middleware), and /metrics."""

import logging
import re
import time
import uuid

from fastapi import Request

from vectorstore import logs, metrics

access_log = logging.getLogger("api.access")
logger = logging.getLogger("api")

# Polled by health checks and scrapers: logged at DEBUG so they don't drown
# the access log. They're still counted in the metrics.
QUIET_ROUTES = {"/status", "/metrics"}
_ROUTE_KEY = "s3vah.route"
UNMATCHED = "<unmatched>"  # one label for every path no route matches (404s, scans)
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:/=+-]{1,128}$")


class ObservabilityMiddleware:
    """Times and counts every HTTP request by route template, logs it, and
    gives it a request id: the client's X-Request-ID if it's sane, or a new
    one. The id is in the response's X-Request-ID header and on every log
    line written while answering. An exception the app didn't handle is
    logged once, with the id, and answered with a 500."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = _incoming_request_id(scope) or uuid.uuid4().hex[:16]
        # Filled in by record_route once the router has matched. The router
        # works on copies of the scope, but they share this dict.
        scope[_ROUTE_KEY] = matched = {}
        token = logs.request_id.set(rid)
        started = time.perf_counter()
        status = {"code": 500, "sent": False}

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                status["code"], status["sent"] = message["status"], True
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", rid.encode())]}
            await send(message)

        metrics.http_in_progress.inc()
        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            logger.exception("unhandled error answering request",
                             extra={"method": scope["method"], "path": scope["path"]})
            if status["sent"]:
                raise  # too late to answer: let the server close the connection
            status["code"] = 500
            await _internal_error(send_with_id)
        finally:
            metrics.http_in_progress.dec()
            seconds = time.perf_counter() - started
            route = matched.get("route") or UNMATCHED
            method = scope["method"]
            metrics.http_requests.labels(method, route, str(status["code"])).inc()
            metrics.http_duration.labels(method, route).observe(seconds)
            level = logging.DEBUG if route in QUIET_ROUTES and status["code"] < 400 else logging.INFO
            access_log.log(level, "request", extra={
                "method": method, "route": route, "path": scope["path"], "status": status["code"],
                "duration_ms": round(seconds * 1000, 2), "client": _client(scope),
            })
            logs.request_id.reset(token)


def record_route(request: Request) -> None:
    """An app-wide dependency: notes the matched route's template
    ("/indexes/{index}/search"), never the raw path, so metric labels stay
    a fixed set. (FastAPI includes routers lazily, so the template isn't in
    the scope the middleware sees.)"""
    matched = request.scope.get(_ROUTE_KEY)
    route = request.scope.get("route")
    if matched is not None and route is not None:
        matched["route"] = getattr(route, "path_format", None) or getattr(route, "path", None)


def _incoming_request_id(scope) -> str | None:
    for name, value in scope.get("headers", ()):
        if name == b"x-request-id":
            text = value.decode("latin-1")
            return text if _REQUEST_ID_RE.match(text) else None
    return None


def _client(scope) -> str | None:
    client = scope.get("client")
    return client[0] if client else None


async def _internal_error(send):
    body = b'{"detail":"Internal Server Error"}'
    await send({"type": "http.response.start", "status": 500,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
