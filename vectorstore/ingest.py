"""Streaming ingestion: documents as JSON Lines, uploaded in batches.

One document a line, as /upload takes it: {"doc_id", "text", "metadata"?,
"expires_at"?, "ttl_seconds"?}; blank lines are skipped. The lines are
read as they come, never all at once, and every BATCH_DOCS documents (or
BATCH_BYTES of lines, if that comes first) are embedded and written as one
batch, as /upload/bulk would. So memory stays at one batch, whatever the
size of the input.

Each batch is all-or-nothing, but the stream isn't: when a line is bad, or
a batch can't be written, the batches before it stay written, and the
error says how far the upload got (`IngestError.through_line`). Writing a
document again replaces it, so sending the same lines again, or only those
after that line, is safe.
"""

import json

from vectorstore.core import parse_expiry

BATCH_DOCS = 256
MAX_BATCH_DOCS = 10_000
BATCH_BYTES = 8 << 20
MAX_LINE_BYTES = 64 << 20


class IngestError(ValueError):
    """An upload that stopped: `uploaded` documents were written, from every
    line up to and including `through_line`; none after it."""

    def __init__(self, message: str, uploaded: int, through_line: int):
        super().__init__(f"{message} (uploaded {uploaded:,} document(s), through line {through_line:,})")
        self.reason, self.uploaded, self.through_line = message, uploaded, through_line


def parse_line(n: int, line) -> tuple | None:
    """Line `n` as an add_documents entry (doc_id, text, metadata, expires_at); None if blank."""
    if isinstance(line, bytes):
        try:
            line = line.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"line {n} isn't UTF-8") from None
    if not line.strip():
        return None
    try:
        doc = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"line {n} isn't valid JSON: {e}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("doc_id"), str) or not isinstance(doc.get("text"), str):
        raise ValueError(f"line {n}: expected an object with a \"doc_id\" and a \"text\" string")  # noqa: TRY004
    try:
        expiry = parse_expiry(doc.get("expires_at"), doc.get("ttl_seconds"))
    except ValueError as e:
        raise ValueError(f"line {n}: {e}") from None
    return doc["doc_id"], doc["text"], doc.get("metadata"), expiry


class Batches:
    """Turns lines, fed one at a time, into batches to write.

    `feed(line)` returns a full batch, or None; `finish()` the last one. A
    batch is (first line, last line, entries). `skip` leaves out the first
    that many lines (to resume after `IngestError.through_line`). Lines are
    counted from 1, blank ones included. After writing a batch, call
    `written(batch, count)`, so an error reports how far the upload got."""

    def __init__(self, batch_docs: int = BATCH_DOCS, batch_bytes: int | None = None, skip: int = 0):
        if isinstance(batch_docs, bool) or not isinstance(batch_docs, int) or not 1 <= batch_docs <= MAX_BATCH_DOCS:
            raise ValueError(f"the batch size must be between 1 and {MAX_BATCH_DOCS:,}")
        if isinstance(skip, bool) or not isinstance(skip, int) or skip < 0:
            raise ValueError("lines to skip must be a whole number, 0 or more")
        self.batch_docs, self.skip = batch_docs, skip
        self.batch_bytes = batch_bytes or BATCH_BYTES
        self.line = 0  # lines read
        self.uploaded = 0  # documents written
        self.through = skip  # every line up to here is written (or skipped)
        self._entries, self._bytes, self._first = [], 0, None

    def feed(self, line):
        self.line += 1
        if self.line <= self.skip:
            return None
        if len(line) > MAX_LINE_BYTES:
            self.fail(f"line {self.line} is longer than {MAX_LINE_BYTES >> 20} MB")
        try:
            entry = parse_line(self.line, line)
        except ValueError as e:
            self.fail(str(e))
        if self._first is None:
            self._first = self.line
        if entry is not None:
            self._entries.append(entry)
            self._bytes += len(line)
        if len(self._entries) >= self.batch_docs or self._bytes >= self.batch_bytes:
            return self._take()
        return None

    def finish(self):
        return self._take() if self._first is not None else None

    def _take(self):
        batch = (self._first, self.line, self._entries)
        self._entries, self._bytes, self._first = [], 0, None
        return batch

    def written(self, batch, count: int) -> None:
        self.uploaded += count
        self.through = batch[1]

    def fail(self, message: str):
        raise IngestError(message, self.uploaded, self.through)

    def summary(self) -> dict:
        return {"count": self.uploaded, "lines": self.line}


def ingest(store, lines, index: str, batch_docs: int = BATCH_DOCS, skip: int = 0, progress=None) -> dict:
    """Upload JSON Lines `lines` (an iterable of str or bytes) to `index`, a
    batch at a time: {"count": documents written, "lines": lines read}.
    Raises IngestError on a bad line or a batch that can't be written, the
    batches before it written. `progress(lines, count)` after each batch."""
    batches = Batches(batch_docs, skip=skip)

    def write(batch):
        if not batch[2]:  # only blank lines
            batches.written(batch, 0)
            return
        try:
            count = store.add_documents(batch[2], index=index)
        except ValueError as e:
            batches.fail(f"lines {batch[0]:,}-{batch[1]:,}: {e}")
        batches.written(batch, count)
        if progress is not None:
            progress(batches.line, batches.uploaded)

    for line in lines:
        batch = batches.feed(line)
        if batch is not None:
            write(batch)
    batch = batches.finish()
    if batch is not None:
        write(batch)
    return batches.summary()
