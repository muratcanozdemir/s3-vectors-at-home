"""Consistent backups of a bucket's indexes, and restores.

A backup is a local directory, or a prefix in a bucket (s3://bucket/prefix,
see `location`), holding each object it copied at its object key
(`indexes/papers.manifest.json`, `segments/papers/<incarnation>/<id>.seg`,
...) plus `backup.json`, a catalog written last: one without it is an
unfinished backup. The catalog lists every file with its size and
MD5, so a restore can check the copy before it writes anything.

Incremental backups. A segment's key names it for good (it's never
rewritten), so a backup given an earlier one as its `base` takes every
segment that one has from it (hard-linked on disk; copied inside the object
store for s3://) and copies only the rest.
Each backup is still complete on its own: delete any of them, the others
are unaffected. Objects are streamed to disk, so memory stays small however
big a segment is.

Consistency without pausing writers. Segments are immutable, and the only
object ever rewritten is an index's manifest. So each index is backed up by
reading its manifest, copying every segment that manifest lists, then
saving that same manifest: the copy is the index exactly as it was when the
manifest was read, whatever happens meanwhile. If compaction deletes a
listed segment before it's copied, the manifest is read again and the
copy continues from the new one (segments already copied are kept).

Restores never overwrite unless asked. Every file is checked first; then,
for each index, segments are uploaded (If-None-Match) and the manifest last,
also If-None-Match, so a running server never sees an index whose segments
aren't there yet. With `replace`, an existing index's manifest is swapped
for the backup's by compare-and-swap; servers reload it (it's a new
incarnation), and compaction later deletes the old segments.
"""

import hashlib
import io
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from minio.commonconfig import CopySource
from minio.error import S3Error

from minio import Minio
from vectorstore import core
from vectorstore.s3vectors import REGISTRY_PREFIX, ROOT

CATALOG = "backup.json"
CATALOG_FORMAT = 1
COPY_ATTEMPTS = 20
IO_WORKERS = 8
CHUNK_BYTES = 1 << 20  # streamed downloads: read and hash this much at a time
# s3:// backups: objects are uploaded in parts of this size (one PUT, whose
# ETag is the MD5, up to it), so this much of each is held in memory.
PART_BYTES = 16 << 20


class BackupError(RuntimeError):
    """A backup or restore that can't go ahead; nothing (more) was written."""


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)  # a file is complete or absent, never half-written


class _Bucket:
    """The object-store operations backup and restore need, on one bucket."""

    def __init__(self, client, bucket: str):
        # A VectorStore with no indexes of its own: for its conditional PUT
        # and its startup check that the store enforces conditions.
        self.store = core.VectorStore(client, None, bucket=bucket, default_index=None, compaction="off")
        self.client, self.bucket = client, bucket

    def keys(self, prefix: str, recursive: bool = False) -> list[str]:
        return [o.object_name for o in self.client.list_objects(self.bucket, prefix=prefix, recursive=recursive)
                if not getattr(o, "is_dir", False) and not o.object_name.endswith("/")]

    def get(self, key: str) -> tuple[bytes, str] | None:
        try:
            return self.store._get_with_etag(key)
        except core.ObjectNotFoundError:
            return None

    def download(self, key: str, path: Path) -> dict | None:
        """Stream object `key` into the file `path`: {"bytes", "md5"}, or
        None if there's no such object. A CHUNK_BYTES buffer at a time."""
        try:
            resp = self.client.get_object(self.bucket, key)
        except S3Error as e:
            if e.code == "NoSuchKey":
                return None
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        h, size = hashlib.md5(), 0
        try:
            with open(tmp, "wb") as f:
                while chunk := resp.read(CHUNK_BYTES):
                    h.update(chunk)
                    size += len(chunk)
                    f.write(chunk)
        finally:
            resp.close()
            resp.release_conn()
        os.replace(tmp, path)
        return {"bytes": size, "md5": h.hexdigest()}

    def etag(self, key: str) -> str | None:
        return self.store._etag(key)

    def put_new(self, key: str, data: bytes) -> bool:
        """PUT only if absent. False if the key exists already."""
        try:
            self.store._put_conditional(key, data, if_match=None)
        except core._WriteConflict:
            return False
        return True

    def put_replacing(self, key: str, data: bytes, etag: str) -> bool:
        try:
            self.store._put_conditional(key, data, if_match=etag)
        except core._WriteConflict:
            return False
        return True


def _index_name(manifest_key: str) -> str:
    """Display name: "papers" (text API) or "media/movies" (S3 Vectors bucket/index)."""
    name = manifest_key.removesuffix(core.MANIFEST_SUFFIX)
    if name.startswith(ROOT):
        bucket, _, index = name[len(ROOT):].partition("/" + core.INDEX_PREFIX)
        return f"{bucket}/{index}"
    return name.removeprefix(core.INDEX_PREFIX)


def _manifest_keys(b: _Bucket, vector_buckets: list[str]) -> list[str]:
    prefixes = [core.INDEX_PREFIX] + [f"{ROOT}{vb}/{core.INDEX_PREFIX}" for vb in vector_buckets]
    return sorted(k for p in prefixes for k in b.keys(p) if k.endswith(core.MANIFEST_SUFFIX))


def _legacy_objects(b: _Bucket) -> list[str]:
    """Objects of layouts older than manifests that haven't been migrated
    yet, so the backup can't include their data. (Once an index has a
    manifest, its old objects are just leftovers: nothing reads them.)"""
    index_keys = set(b.keys(core.INDEX_PREFIX))
    legacy = [
        k for k in sorted(index_keys)
        if k.endswith(core.LEGACY_V3_SUFFIX)
        and core.manifest_key(k[len(core.INDEX_PREFIX): -len(core.LEGACY_V3_SUFFIX)]) not in index_keys
    ]
    if core.manifest_key(core.DEFAULT_INDEX) not in index_keys and core.legacy_v3_key(core.DEFAULT_INDEX) not in legacy:
        legacy += [k for k in b.keys("") if k in (core.LEGACY_V2_INDEX_OBJ, "faiss.index", "index.ids.json")]
    return sorted(legacy)


class _Local:
    """A backup in a local directory: each object a file at its key."""

    remote = False

    def __init__(self, path):
        self.path = Path(path)

    def __str__(self) -> str:
        return str(self.path)

    def same_as(self, other) -> bool:
        return not other.remote and self.path.resolve() == other.path.resolve()

    def start(self) -> None:
        """Get ready to hold a new backup: refuses unless empty or absent."""
        if self.path.exists() and any(self.path.iterdir()):
            raise BackupError(f"{self} isn't empty: back up into a new directory")
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, key: str, data: bytes) -> None:
        _write_file(self.path / key, data)

    def read(self, key: str) -> bytes | None:
        try:
            return (self.path / key).read_bytes()
        except FileNotFoundError:
            return None

    def receive(self, b: "_Bucket", key: str) -> dict | None:
        """Copy object `key` of the bucket being backed up here: {"bytes", "md5"}, or None if it's gone."""
        return b.download(key, self.path / key)

    def take(self, base: "_Local", key: str, info: dict) -> bool:
        """Put the `base` backup's copy of `key` (catalogued as `info`) here, without downloading it."""
        src, path = base.path / key, self.path / key
        try:
            if src.stat().st_size != info["bytes"]:
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, path)  # same disk: no copy, no extra space
            except OSError:
                shutil.copyfile(src, path)  # another disk, or links not allowed
        except FileNotFoundError:
            return False
        return True

    def verify(self, key: str, info: dict) -> None:
        try:
            with open(self.path / key, "rb") as f:
                _check(f, key, info, self)
        except FileNotFoundError:
            raise BackupError(f"{self.path / key} is missing from the backup") from None


class _Remote:
    """A backup in a bucket (s3://bucket/prefix): each object at prefix + its
    key. On the object store being backed up, or on another one (see
    `location`). Objects are streamed through, PART_BYTES at a time."""

    remote = True

    def __init__(self, client, bucket: str, prefix: str):
        self.client, self.bucket, self.prefix = client, bucket, prefix

    def __str__(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}".removesuffix("/")

    def same_as(self, other) -> bool:
        return other.remote and other.client is self.client and (other.bucket, other.prefix) == (
            self.bucket, self.prefix)

    def _objects(self) -> list[str]:
        return [o.object_name for o in self.client.list_objects(self.bucket, prefix=self.prefix, recursive=True)]

    def start(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
        elif self._objects():
            raise BackupError(f"{self} isn't empty: back up to a new prefix")

    def write(self, key: str, data: bytes) -> None:
        self.client.put_object(self.bucket, self.prefix + key, io.BytesIO(data), len(data))

    def read(self, key: str) -> bytes | None:
        try:
            resp = self.client.get_object(self.bucket, self.prefix + key)
        except S3Error as e:
            if e.code in ("NoSuchKey", "NoSuchBucket"):
                return None
            raise
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()

    def receive(self, b: "_Bucket", key: str) -> dict | None:
        try:
            resp = b.client.get_object(b.bucket, key)
        except S3Error as e:
            if e.code == "NoSuchKey":
                return None
            raise
        reader = _Hashing(resp)
        try:
            self.client.put_object(self.bucket, self.prefix + key, reader, -1, part_size=PART_BYTES)
        finally:
            resp.close()
            resp.release_conn()
        return {"bytes": reader.size, "md5": reader.md5.hexdigest()}

    def take(self, base: "_Remote", key: str, info: dict) -> bool:
        if base.client is not self.client:
            return False
        try:
            if self.client.stat_object(base.bucket, base.prefix + key).size != info["bytes"]:
                return False
            # A copy inside the object store: nothing comes through here.
            self.client.copy_object(self.bucket, self.prefix + key, CopySource(base.bucket, base.prefix + key))
        except S3Error as e:
            if e.code == "NoSuchKey":
                return False
            raise
        return True

    def verify(self, key: str, info: dict) -> None:
        try:
            stat = self.client.stat_object(self.bucket, self.prefix + key)
        except S3Error as e:
            if e.code == "NoSuchKey":
                raise BackupError(f"{self}/{key} is missing from the backup") from None
            raise
        if stat.size != info["bytes"]:
            raise BackupError(f"{self}/{key} is damaged (its size doesn't match {CATALOG})")
        if (stat.etag or "").strip('"') == info["md5"]:
            return  # uploaded in one part: its ETag is its MD5
        resp = self.client.get_object(self.bucket, self.prefix + key)
        try:
            _check(resp, key, info, self)
        finally:
            resp.close()
            resp.release_conn()


class _Hashing:
    """A readable stream that hashes and counts what's read through it."""

    def __init__(self, stream):
        self.stream, self.md5, self.size = stream, hashlib.md5(), 0

    def read(self, n: int = -1) -> bytes:
        data = self.stream.read(n if n is not None and n >= 0 else CHUNK_BYTES)
        self.md5.update(data)
        self.size += len(data)
        return data


def _check(stream, key: str, info: dict, where) -> None:
    """Raise BackupError unless `stream` holds the bytes catalogued as `info`."""
    h, size = hashlib.md5(), 0
    while chunk := stream.read(CHUNK_BYTES):
        h.update(chunk)
        size += len(chunk)
    if size != info["bytes"] or h.hexdigest() != info["md5"]:
        raise BackupError(f"{where}/{key} is damaged (its size or checksum doesn't match {CATALOG})")


def backup_client_from_env(client):
    """The object store backups go to with s3:// (and restores read from):
    S3VAH_BACKUP_ENDPOINT, with S3VAH_BACKUP_ACCESS_KEY,
    S3VAH_BACKUP_SECRET_KEY and S3VAH_BACKUP_SECURE, if it's set; else
    `client`, the one being backed up."""
    endpoint = os.environ.get("S3VAH_BACKUP_ENDPOINT")
    if not endpoint:
        return client
    missing = [v for v in ("S3VAH_BACKUP_ACCESS_KEY", "S3VAH_BACKUP_SECRET_KEY") if not os.environ.get(v)]
    if missing:
        raise BackupError(f"S3VAH_BACKUP_ENDPOINT is set, so set {' and '.join(missing)} too")
    return Minio(endpoint, access_key=os.environ["S3VAH_BACKUP_ACCESS_KEY"],
                 secret_key=os.environ["S3VAH_BACKUP_SECRET_KEY"],
                 secure=os.environ.get("S3VAH_BACKUP_SECURE", "false").lower() == "true")


def location(where, client):
    """Where a backup is: a local directory, or "s3://bucket/prefix" on the
    object store `backup_client_from_env(client)` names."""
    if isinstance(where, (_Local, _Remote)):
        return where
    where = str(where)
    if not where.startswith("s3://"):
        return _Local(where)
    bucket, _, prefix = where[len("s3://"):].partition("/")
    if not bucket:
        raise BackupError(f"{where!r}: name a bucket, as in s3://bucket/prefix")
    prefix = prefix.strip("/")
    return _Remote(backup_client_from_env(client), bucket, prefix + "/" if prefix else "")


class _Reuse:
    """Segments an earlier backup (`base`) has, to take instead of copy."""

    def __init__(self, base, dest):
        self.base, self.dest = base, dest
        self.files = _read_catalog(base)["files"] if base is not None else {}
        self.linked = self.downloaded = 0  # bytes

    def take(self, key: str) -> dict | None:
        """Put the base's copy of segment `key` in the new backup: its
        catalog entry, or None if the base hasn't got it (or it has gone)."""
        info = self.files.get(key)
        if info is None or not key.endswith(".seg") or not self.dest.take(self.base, key, info):
            return None
        self.linked += info["bytes"]
        return dict(info)


def backup(client, bucket: str, dest, log=print, base=None, graphs: bool = False) -> dict:
    """Back up every index in `bucket` (text API and S3 Vectors) to `dest`:
    a directory that must not exist or be empty, or an empty
    "s3://bucket/prefix" (see `location`). Returns the catalog.

    `base`, an earlier backup of the same kind, makes it incremental:
    segments that one has are taken from it (see the module docstring).
    `graphs` also copies approximate indexes' saved HNSW graphs, so a
    restored index needn't build one; they're about the size of the
    index's vectors."""
    dest = location(dest, client)
    base = location(base, client) if base is not None else None
    if base is not None and base.remote != dest.remote:
        raise BackupError("a backup and its base must both be directories, or both s3://")
    if base is not None and base.same_as(dest):
        raise BackupError("back up into a new directory (or prefix), not the base backup's")
    if dest.remote and dest.client is client and dest.bucket == bucket:
        raise BackupError(f"back up to another bucket than {bucket!r}, the one being backed up")
    reuse = _Reuse(base, dest)
    dest.start()
    b = _Bucket(client, bucket)
    files: dict[str, dict] = {}

    def save(key: str, data: bytes) -> None:
        dest.write(key, data)
        files[key] = {"bytes": len(data), "md5": _md5(data)}

    # S3 Vectors buckets: their registry entries (skipping ones being deleted).
    vector_buckets = []
    for key in sorted(b.keys(REGISTRY_PREFIX)):
        got = b.get(key)
        if got is None:
            continue
        try:
            state = json.loads(got[0]).get("state")
        except ValueError:
            raise BackupError(f"the S3 Vectors registry entry {key!r} is unreadable") from None
        if state == "deleting":
            continue
        save(key, got[0])
        vector_buckets.append(key[len(REGISTRY_PREFIX): -len(".json")])

    indexes = []
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for mkey in _manifest_keys(b, vector_buckets):
            entry = _backup_index(b, mkey, dest, files, pool, reuse)
            if entry is None:
                continue
            if graphs:
                _backup_graph(b, mkey, entry, dest, files, reuse)
            indexes.append(entry)
            log(f"{entry['name']}: {len(entry['segments'])} segment(s), {entry['bytes']:,} bytes"
                + (", with its graph" if entry.get("graph") else ""))

    # The text API's aliases. A restore puts back those whose index it restores.
    aliases = {}
    got = b.get(core.ALIASES_KEY)
    if got is not None:
        aliases = json.loads(got[0])["aliases"]
        if aliases:
            log(f"aliases: {', '.join(f'{a} -> {i}' for a, i in sorted(aliases.items()))}")

    legacy = _legacy_objects(b)
    if legacy:
        log(
            f"warning: not backed up, indexes in an older layout not yet migrated: {', '.join(legacy)}. "
            "Use them once (any request does), then back up again."
        )
    catalog = {
        "format": CATALOG_FORMAT,
        "created": time.time(),
        "bucket": bucket,
        "vector_buckets": vector_buckets,
        "indexes": indexes,
        "aliases": aliases,
        "base": str(base) if base is not None else None,
        "graphs": graphs,
        "bytes_downloaded": reuse.downloaded,
        "bytes_linked": reuse.linked,
        "files": files,
        "skipped_legacy": legacy,
    }
    dest.write(CATALOG, json.dumps(catalog, indent=1, sort_keys=True).encode())
    return catalog


def _backup_graph(b: _Bucket, mkey: str, entry: dict, dest, files: dict, reuse: _Reuse) -> None:
    """Copy the saved graph of the manifest's incarnation, if there is one.
    (Always downloaded: a graph's key is rewritten as the graph is saved
    again, so an earlier backup's copy may be out of date.)"""
    manifest = core._decode_manifest(dest.read(mkey), mkey)
    if manifest.get("search", {}).get("mode") != "approximate":
        return
    prefix = mkey[: mkey.index(core.INDEX_PREFIX)]
    name = mkey[len(prefix) + len(core.INDEX_PREFIX): -len(core.MANIFEST_SUFFIX)]
    key = f"{prefix}{core.GRAPH_PREFIX}{name}/{manifest['incarnation']}.hnsw"
    info = dest.receive(b, key)
    if info is not None:
        files[key] = info
        entry["graph"] = key
        reuse.downloaded += info["bytes"]


def _backup_index(b: _Bucket, mkey: str, dest, files: dict, pool, reuse: "_Reuse") -> dict | None:
    """Copy one index as of one manifest version; None if it was deleted meanwhile."""
    copied: set[str] = set()
    for _ in range(COPY_ATTEMPTS):
        got = b.get(mkey)
        if got is None:
            return None  # deleted since it was listed
        blob = got[0]
        manifest = core._decode_manifest(blob, mkey)
        needed = [e["key"] for e in manifest["segments"] if e["key"] not in copied]

        def copy(key: str) -> bool:
            info = reuse.take(key)
            if info is None:
                info = dest.receive(b, key)
                if info is None:
                    return False
                reuse.downloaded += info["bytes"]
            files[key] = info
            return True

        results = list(pool.map(copy, needed))
        copied.update(k for k, ok in zip(needed, results) if ok)
        if not all(results):
            continue  # merged away meanwhile: a newer manifest lists what replaced it
        dest.write(mkey, blob)
        files[mkey] = {"bytes": len(blob), "md5": _md5(blob)}
        segments = [e["key"] for e in manifest["segments"]]
        return {
            "name": _index_name(mkey),
            "manifest": mkey,
            "segments": segments,
            "bytes": sum(files[k]["bytes"] for k in segments),
        }
    raise BackupError(f"index {_index_name(mkey)!r} kept changing under the backup; try again")


def _read_catalog(src) -> dict:
    blob = src.read(CATALOG)
    if blob is None:
        raise BackupError(f"{src} has no {CATALOG}: not a backup, or an unfinished one")
    try:
        catalog = json.loads(blob)
    except ValueError:
        raise BackupError(f"{src}/{CATALOG} is unreadable") from None
    if catalog.get("format") != CATALOG_FORMAT:
        raise BackupError(f"{src}/{CATALOG} is format {catalog.get('format')!r}; this version reads {CATALOG_FORMAT}")
    return catalog


def restore(client, bucket: str, src, only=None, replace: bool = False, dry_run: bool = False, log=print) -> list[str]:
    """Restore the indexes in backup `src` (a directory, or s3://; see
    `location`) into `bucket`; `only`: just these
    names (as `backup` logs them). Returns the names restored. Raises
    BackupError, writing nothing, if a file is damaged or missing, a name
    isn't in the backup, or an index exists already (without `replace`)."""
    src = location(src, client)
    catalog = _read_catalog(src)
    by_name = {e["name"]: e for e in catalog["indexes"]}
    wanted = list(by_name) if not only else list(dict.fromkeys(only))
    unknown = [n for n in wanted if n not in by_name]
    if unknown:
        raise BackupError(f"not in this backup: {', '.join(unknown)} (it has: {', '.join(by_name) or 'nothing'})")
    entries = [by_name[n] for n in wanted]

    # 1. Every file is there and intact, before anything is written.
    # (Checked by streaming, or for s3:// by size and ETag where that's the
    # MD5; each is read again only to upload it.)
    if only:
        vector_buckets = sorted({e["name"].split("/")[0] for e in entries if "/" in e["name"]})
    else:
        vector_buckets = list(catalog.get("vector_buckets", []))  # empty ones too
    keys = [k for e in entries for k in (*e["segments"], *([e["graph"]] if e.get("graph") else []), e["manifest"])]
    keys += [f"{REGISTRY_PREFIX}{vb}.json" for vb in vector_buckets]
    for key in keys:
        info = catalog["files"].get(key)
        if info is None:
            raise BackupError(f"{CATALOG} doesn't list {key}")
        src.verify(key, info)

    def data(key: str) -> bytes:
        blob = src.read(key)
        if blob is None or _md5(blob) != catalog["files"][key]["md5"]:
            raise BackupError(f"{src}/{key} changed during the restore")
        return blob

    # 2. No clashes with what the bucket holds now.
    b = _Bucket(client, bucket)
    existing = {e["manifest"]: b.etag(e["manifest"]) for e in entries}
    clashes = [e["name"] for e in entries if existing[e["manifest"]] is not None]
    if clashes and not replace:
        raise BackupError(f"these indexes exist already: {', '.join(clashes)} (pass --replace to overwrite them)")
    for vb in vector_buckets:
        got = b.get(f"{REGISTRY_PREFIX}{vb}.json")
        if got is not None and json.loads(got[0]).get("state") == "deleting":
            raise BackupError(f"vector bucket {vb!r} is being deleted; restore once it's gone")
    if dry_run:
        for e in entries:
            log(f"would restore {e['name']}" + (" (replacing it)" if e["name"] in clashes else ""))
        return [e["name"] for e in entries]

    # 3. Write: vector buckets, then per index its segments, then its manifest.
    for vb in vector_buckets:
        key = f"{REGISTRY_PREFIX}{vb}.json"
        if b.put_new(key, data(key)):
            log(f"created vector bucket {vb}")
    restored = []
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for e in entries:
            def upload(key: str) -> None:
                blob = data(key)
                if not b.put_new(key, blob) and b.etag(key) != _md5(blob):
                    raise BackupError(f"{key} exists in the bucket with different content")

            list(pool.map(upload, e["segments"]))
            if e.get("graph"):  # before the manifest, so the first worker to load the index finds it
                b.put_new(e["graph"], data(e["graph"]))
            mkey, etag = e["manifest"], existing[e["manifest"]]
            blob = data(mkey)
            ok = b.put_new(mkey, blob) if etag is None else b.put_replacing(mkey, blob, etag)
            if not ok:
                raise BackupError(
                    f"index {e['name']!r} changed while restoring (another process wrote to it); "
                    f"restored so far: {', '.join(restored) or 'none'}"
                )
            restored.append(e["name"])
            log(f"restored {e['name']}" + (" (replaced)" if etag is not None else ""))
    _restore_aliases(b, catalog.get("aliases", {}), restored, replace, log)
    return restored


def _restore_aliases(b: _Bucket, aliases: dict, restored: list[str], replace: bool, log) -> None:
    """Put back the backup's aliases of the indexes just restored. One the
    bucket has already, pointing elsewhere, is kept, unless `replace`."""
    current = b.store.list_aliases()
    for alias, index in sorted(aliases.items()):
        if index not in restored or current.get(alias) == index:
            continue
        if alias in current and not replace:
            log(f"kept alias {alias} -> {current[alias]} (the backup's points to {index}; --replace to move it)")
            continue
        try:
            b.store.set_alias(alias, index)
        except (core.NameTakenError, core.IndexNotFoundError) as e:
            log(f"alias {alias} not restored: {e}")
            continue
        log(f"alias {alias} -> {index}")
