# Index a bucket of files

A common reason to run a vector store next to MinIO is to search the files already in it: a bucket of manuals, notes or exported pages. The server doesn't read your buckets itself. This guide is a short script that does it with the [text API](text-api.md): it reads every text file in a bucket, uploads each as a document, and on later runs uploads only what changed and removes what was deleted.

It uses only the standard library and the `minio` package, which comes with `pip install s3-vectors-at-home` (or `pip install minio` on its own). Copy it and change it to suit your files.

## The script

Save this as `index_bucket.py`:

<!-- docs-test: file index_bucket.py -->
```python
"""Index the text files in a MinIO bucket into s3-vectors-at-home, and keep the index in sync.

    python index_bucket.py BUCKET [--prefix PREFIX] [--index INDEX] [--api URL]

Reads MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY (and MINIO_SECURE).
Each file is one document: its key is the doc_id (URL-quoted, since a doc_id
can't hold "/"), and its metadata says where it came from. The server splits
long files into chunks itself. Run it again to sync: new and changed files
are uploaded, deleted ones removed, unchanged ones left alone.
"""

import argparse
import hashlib
import html.parser
import http.client
import json
import os
import sys
import urllib.parse

from minio import Minio


class _HTMLText(html.parser.HTMLParser):
    """The text of an HTML page, without its scripts and styles."""

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_text(data: bytes) -> str:
    parser = _HTMLText()
    parser.feed(data.decode("utf-8", errors="replace"))
    return " ".join(" ".join(parser.parts).split())


def pdf_text(data: bytes) -> str:
    import io

    from pypdf import PdfReader  # pip install pypdf

    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)


EXTRACT = {
    ".txt": lambda data: data.decode("utf-8", errors="replace"),
    ".md": lambda data: data.decode("utf-8", errors="replace"),
    ".html": html_text,
    ".htm": html_text,
    ".pdf": pdf_text,
}


def doc_id(key: str) -> str:
    quoted = urllib.parse.quote(key, safe="")
    return quoted if len(quoted) <= 512 else hashlib.sha256(key.encode()).hexdigest()


class API:
    def __init__(self, url: str, index: str):
        u = urllib.parse.urlsplit(url)
        self.host, self.base = u.netloc, f"/indexes/{urllib.parse.quote(index, safe='')}"
        self.index = index

    def call(self, method, path, body=None, headers=None, ok=(200,)):
        conn = http.client.HTTPConnection(self.host, timeout=300)
        chunked = body is not None and not isinstance(body, (bytes, str))  # a generator: streamed
        conn.request(method, path, body=body, headers=headers or {}, encode_chunked=chunked)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        if resp.status not in ok:
            sys.exit(f"{method} {path}: {resp.status} {data.decode(errors='replace')}")
        return resp.status, json.loads(data) if data else None

    def ensure_index(self):
        body = json.dumps({"name": self.index})
        self.call("POST", "/indexes", body, {"content-type": "application/json"}, ok=(201, 409))

    def indexed(self) -> dict:
        """{doc_id: etag} of the documents this script put in the index."""
        out, skip = {}, 0
        while True:
            _, page = self.call("GET", f"{self.base}/documents?skip={skip}&limit=1000")
            for d in page["documents"]:
                if "etag" in d["metadata"]:
                    out[d["doc_id"]] = d["metadata"]["etag"]
            if len(page["documents"]) < 1000:
                return out
            skip += 1000

    def upload(self, lines) -> int:
        """Stream JSON Lines to /upload/stream: memory stays at one file."""
        _, got = self.call("POST", f"{self.base}/upload/stream", (line.encode() + b"\n" for line in lines),
                           {"content-type": "application/x-ndjson"})
        return got["count"]

    def delete(self, doc_id):
        self.call("DELETE", f"{self.base}/document/{urllib.parse.quote(doc_id, safe='')}", ok=(200, 404))


def sync(bucket: str, prefix: str, api: API, client: Minio) -> dict:
    api.ensure_index()
    before = api.indexed()
    seen, changed = set(), []
    for obj in client.list_objects(bucket, prefix=prefix, recursive=True):
        extract = EXTRACT.get(os.path.splitext(obj.object_name)[1].lower())
        if extract is None or obj.is_dir:
            continue
        did, etag = doc_id(obj.object_name), obj.etag.strip('"')
        seen.add(did)
        if before.get(did) != etag:
            changed.append((did, obj.object_name, etag))

    def lines():
        for did, key, etag in changed:
            resp = client.get_object(bucket, key)
            try:
                text = EXTRACT[os.path.splitext(key)[1].lower()](resp.read())
            finally:
                resp.close()
                resp.release_conn()
            metadata = {"bucket": bucket, "source": key, "etag": etag}
            yield json.dumps({"doc_id": did, "text": text, "metadata": metadata})

    uploaded = api.upload(lines()) if changed else 0
    gone = [d for d in before if d not in seen]
    for d in gone:
        api.delete(d)
    return {"uploaded": uploaded, "deleted": len(gone), "unchanged": len(seen) - len(changed)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bucket")
    ap.add_argument("--prefix", default="", help="only keys under this prefix")
    ap.add_argument("--index", help="the index to fill (default: the bucket's name)")
    ap.add_argument("--api", default="http://localhost:8000", help="the s3-vectors-at-home server")
    args = ap.parse_args()
    client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
                   secret_key=os.environ["MINIO_SECRET_KEY"],
                   secure=os.environ.get("MINIO_SECURE", "false").lower() == "true")
    got = sync(args.bucket, args.prefix, API(args.api, args.index or args.bucket), client)
    print(f"uploaded {got['uploaded']}, deleted {got['deleted']}, unchanged {got['unchanged']}")


if __name__ == "__main__":
    main()
```

- **Which files:** `.txt`, `.md`, `.html` and `.htm` with the standard library, and `.pdf` if [`pypdf`](https://pypi.org/project/pypdf/) is installed. Add an entry to `EXTRACT` for any other kind: a function from the file's bytes to its text.
- **Documents:** one per file, whatever its length: the server [splits long texts into chunks](text-api.md#long-documents) and searches them all. Each document's metadata has `bucket`, `source` (the key) and `etag`, the object's ETag, which is how a later run knows a file hasn't changed.
- **Uploads** go to [`/upload/stream`](text-api.md#adding-documents) as JSON Lines, one file at a time, so the script never holds more than one file in memory, and the server writes them in batches as they arrive.
- **Other documents** in the index, without an `etag`, are left alone.

## Run it

Some files to index. Here they're uploaded with the same `minio` package; in practice they're whatever is already in your bucket.

```python
import io
import os

from minio import Minio

client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
if not client.bucket_exists("handbook"):
    client.make_bucket("handbook")
files = {
    "hr/leave.md": "# Leave\n\nEveryone gets 25 days of paid leave a year. Ask your manager two weeks ahead.",
    "it/laptops.txt": "Laptops are replaced every three years. Report a broken laptop to the IT desk.",
    "it/vpn.html": "<html><head><style>p {color: red}</style></head><body><h1>VPN</h1>"
                   "<p>Connect to the VPN before opening internal sites from home.</p></body></html>",
    "logo.png": "not text: skipped",
}
for key, text in files.items():
    data = text.encode()
    client.put_object("handbook", key, io.BytesIO(data), len(data))
```

Index the bucket, into an index of the same name:

```bash
python index_bucket.py handbook | grep -x "uploaded 3, deleted 0, unchanged 0"
curl -sf -X POST localhost:8000/indexes/handbook/search -H 'content-type: application/json' \
  -d '{"query": "working from home", "top_k": 1}' | jq -e '.results[0].metadata.source == "it/vpn.html"'
```

The `source` in each result's metadata names the file it came from.

## Keep it in sync

Run it again whenever files change. Only the new and changed files are uploaded, so a run over a big bucket that changed a little is cheap: one listing, one page of the index's documents per 1,000 files, and the changed files.

```python
import io
import os

from minio import Minio

client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
data = b"Laptops are replaced every four years. Report a broken laptop to the IT desk."
client.put_object("handbook", "it/laptops.txt", io.BytesIO(data), len(data))  # changed
client.remove_object("handbook", "hr/leave.md")  # deleted
```

```bash
python index_bucket.py handbook | grep -x "uploaded 1, deleted 1, unchanged 1"
curl -sf localhost:8000/indexes/handbook/status | jq -e '.document_count == 2'
```

- **On a schedule:** run it from cron, or a Kubernetes CronJob, every few minutes.
- **As files change:** MinIO can call a webhook on every upload and delete. Point a [bucket notification](https://min.io/docs/minio/linux/administration/monitoring/publish-events-to-webhook.html) at a small service that runs `sync` (or uploads and deletes just the one file named in the event):

<!-- docs-test: skip -->
```bash
mc admin config set local notify_webhook:handbook endpoint="http://indexer:8080/"
mc admin service restart local
mc event add local/handbook arn:minio:sqs::handbook:webhook --event put,delete
```

- **Many files at once:** the first run over a large bucket uploads everything, a batch of 256 at a time. If it stops, run it again: what was uploaded is unchanged by then, and skipped.
- **Searching by file:** each file is one document, so results are already one per file, and [`passages`](text-api.md#long-documents) shows the part of a long file that matched. To search some files only, [filter](filters.md) on `source`, as in `{"source": {"$in": ["it/vpn.html"]}}`, or on `bucket` when several buckets share an index. If you split files into several documents yourself, [`group_by`](text-api.md#similar-documents-grouping-and-diversity) on `source` keeps one result per file.

Clean up:

```python
import os

from minio import Minio

client = Minio(os.environ["MINIO_ENDPOINT"], access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)
for obj in client.list_objects("handbook", recursive=True):
    client.remove_object("handbook", obj.object_name)
client.remove_bucket("handbook")
```

```bash
curl -sf -X DELETE localhost:8000/indexes/handbook
```
