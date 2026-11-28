"""Logging setup: one format for every line the server writes.

S3VAH_LOG_FORMAT picks text (default; for people) or json (one object a
line; for log collectors). S3VAH_LOG_LEVEL sets the level (default INFO).
Both apply to uvicorn's own lines too, so the output is uniform.

Structured fields go in `extra=`, and the message stays a fixed string:

    logger.info("index loaded", extra={"index": name, "documents": n})

JSON puts them in the object; text appends them as key=value. Every line
written while answering a request carries its request_id: the client's
X-Request-ID header, or one made up, and returned in the response.
"""

import contextvars
import json
import logging
import os
import sys
import time

request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("s3vah_request_id", default=None)

# LogRecord's own attributes: anything else on a record came from `extra=`.
# (color_message: uvicorn's copy of the message with terminal colour codes.)
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message", "asctime", "request_id", "color_message",
}
_FORMATS = ("text", "json")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            record.request_id = request_id.get()
        return True


def _extras(record: logging.LogRecord) -> dict:
    return {k: v for k, v in vars(record).items() if k not in _STANDARD and not k.startswith("_")}


def _timestamp(record: logging.LogRecord) -> str:
    ms = int(record.msecs)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{ms:03d}Z"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "time": _timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        rid = getattr(record, "request_id", None)
        if rid:
            out["request_id"] = rid
        out.update(_extras(record))
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = f"{_timestamp(record)} {record.levelname:<7} {record.name}: {record.getMessage()}"
        fields = _extras(record)
        rid = getattr(record, "request_id", None)
        if rid:
            fields = {"request_id": rid, **fields}
        if fields:
            line += " " + " ".join(f"{k}={_text_value(v)}" for k, v in fields.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def _text_value(v) -> str:
    text = v if isinstance(v, str) else json.dumps(v, default=str, ensure_ascii=False)
    return json.dumps(text, ensure_ascii=False) if not text or any(c in text for c in ' "=\n') else text


def configure(default_level: str = "INFO") -> None:
    """Send every log line (the app's and uvicorn's) to stderr in the chosen format.

    Idempotent. Reads S3VAH_LOG_FORMAT and S3VAH_LOG_LEVEL; raises
    ValueError for a value it doesn't know, so a typo fails at startup.
    """
    fmt = os.environ.get("S3VAH_LOG_FORMAT", "text").strip().lower() or "text"
    if fmt not in _FORMATS:
        raise ValueError(f"S3VAH_LOG_FORMAT must be one of {', '.join(_FORMATS)}, not {fmt!r}")
    level_name = (os.environ.get("S3VAH_LOG_LEVEL") or default_level).strip().upper()
    level = logging.getLevelNamesMapping().get(level_name)
    if level is None:
        raise ValueError(f"S3VAH_LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, not {level_name!r}")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(_RequestIdFilter())
    handler._s3vah = True  # ours: replaced, not stacked, on reconfiguring
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if not getattr(h, "_s3vah", False)] + [handler]
    root.setLevel(level)
    # uvicorn's loggers have their own handlers and don't propagate: route
    # them through ours. Its access log is replaced by the API's (with the
    # route, duration and request id), so it's switched off.
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers, lg.propagate = [], True
        lg.setLevel(level)
    # HTTP client libraries log every request they make at INFO: noise here.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
    access = logging.getLogger("uvicorn.access")
    access.handlers, access.propagate, access.disabled = [], False, True
