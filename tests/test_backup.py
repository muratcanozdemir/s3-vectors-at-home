"""Backups to a directory or a bucket, and restores (vectorstore.backup), on the fake object store."""

import hashlib
import json

import numpy as np
import pytest

from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import backup as bk
from vectorstore import core
from vectorstore.core import BUCKET, VectorStore
from vectorstore.s3vectors import S3VectorsService

QUIET = {"log": lambda *_: None}


def _text_store(client):
    return VectorStore(client, FakeEmbedder(window=4), compaction="inline", graph_build="inline")


def _fill(client):
    """A bucket with text indexes (one chunked, one approximate) and S3 Vectors data."""
    store = _text_store(client)
    store.add_documents([(f"d{i}", f"default doc {i}", {"n": i}) for i in range(10)])
    store.create_index("papers")
    store.add_documents([("long", " ".join(f"w{j}" for j in range(20)), {"k": 1}), ("short", "tiny", {})], index="papers")
    store.delete_document("short", index="papers")
    store.create_index("ann", search={"mode": "approximate"})
    store.add_documents([(f"a{i}", f"ann doc {i}", {}) for i in range(5)], index="ann")
    svc = S3VectorsService(client, compaction="inline", graph_build="inline")
    for vb in ("media", "empty"):
        svc.create_vector_bucket({"vectorBucketName": vb})
    svc.create_index({"vectorBucketName": "media", "indexName": "movies", "dataType": "float32", "dimension": 3,
                      "distanceMetric": "cosine"})
    svc.put_vectors({"vectorBucketName": "media", "indexName": "movies",
                     "vectors": [{"key": "alien", "data": {"float32": [0.2, 0.8, 0.0]}, "metadata": {"year": 1979}}]})
    return store, svc


def _snapshot(client):
    """What the bucket's indexes answer, to compare a restored bucket with."""
    store = _text_store(client)
    svc = S3VectorsService(client, compaction="off")
    return {
        "indexes": store.list_indexes(),
        "docs": {i: [store.get_document(d["doc_id"], index=i) for d in store.list_documents(index=i)]
                 for i in store.list_indexes()},
        "search": store.search_with_scores("w5 w6 w7 w8", top_k=3, index="papers", passages=True),
        "info": {i: store.index_info(i)["search"] for i in store.list_indexes()},
        "vector_buckets": sorted(b["vectorBucketName"] for b in svc.list_vector_buckets({})["vectorBuckets"]),
        "movies": svc.get_vectors({"vectorBucketName": "media", "indexName": "movies", "keys": ["alien"],
                                   "returnData": True, "returnMetadata": True}),
    }


def test_round_trip_restores_every_index_exactly(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    catalog = bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    assert sorted(e["name"] for e in catalog["indexes"]) == ["ann", "default", "media/movies", "papers"]
    assert catalog["vector_buckets"] == ["empty", "media"]
    target = FakeMinioClient()
    restored = bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    assert sorted(restored) == ["ann", "default", "media/movies", "papers"]
    assert _snapshot(target) == _snapshot(source)


def test_the_catalog_is_written_last_and_lists_every_file(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    catalog = json.loads((tmp_path / "b" / bk.CATALOG).read_text())
    on_disk = {str(p.relative_to(tmp_path / "b")) for p in (tmp_path / "b").rglob("*") if p.is_file()}
    assert on_disk == set(catalog["files"]) | {bk.CATALOG}
    assert not any(name.endswith(".tmp") for name in on_disk)


def test_a_segment_merged_away_mid_backup_is_followed_to_the_new_manifest(tmp_path, monkeypatch):
    source = FakeMinioClient()
    store = VectorStore(source, FakeEmbedder(), compaction="off")
    for i in range(6):  # six separate segments
        store.add_document(f"d{i}", f"doc {i}")
    assert store.index_stats()["segments"] == 6
    want = sorted(d["doc_id"] for d in store.list_documents())
    real_get, real_download = bk._Bucket.get, bk._Bucket.download
    fetched, compacted = [], []

    def get(self, key):  # manifests
        got = real_get(self, key)
        fetched.append((key, got is not None))
        return got

    def download(self, key, path):  # segments
        if not compacted:
            compacted.append(key)
            store.compact()  # merges every segment and deletes the originals
        got = real_download(self, key, path)
        fetched.append((key, got is not None))
        return got

    monkeypatch.setattr(bk._Bucket, "get", get)
    monkeypatch.setattr(bk._Bucket, "download", download)
    catalog = bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    assert (compacted[0], False) in fetched  # the first segment really was gone when fetched...
    manifest_reads = [k for k, _ in fetched if k.endswith(core.MANIFEST_SUFFIX)]
    assert len(manifest_reads) == 2  # ...so the manifest was read again
    [entry] = [e for e in catalog["indexes"] if e["name"] == "default"]
    assert len(entry["segments"]) == 1  # the compacted manifest's one segment
    target = FakeMinioClient()
    bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    assert sorted(d["doc_id"] for d in _text_store(target).list_documents()) == want


def test_writes_during_a_backup_dont_tear_an_index(tmp_path, monkeypatch):
    """The copy is the index as of one manifest: all of a concurrent write, or none of it."""
    source = FakeMinioClient()
    store = _text_store(source)
    store.add_documents([(f"d{i}", f"doc {i}") for i in range(5)])
    real_download = bk._Bucket.download
    written = []

    def download(self, key, path):
        got = real_download(self, key, path)
        if key.endswith(".seg") and not written:
            written.append(1)
            store.add_documents([("late-1", "late"), ("late-2", "late")])
            store.delete_document("d0")
        return got

    monkeypatch.setattr(bk._Bucket, "download", download)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    assert written  # the writes really happened mid-backup
    target = FakeMinioClient()
    bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    assert sorted(d["doc_id"] for d in _text_store(target).list_documents()) == [f"d{i}" for i in range(5)]


def test_restore_refuses_existing_indexes_and_writes_nothing(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    target = FakeMinioClient()
    _text_store(target).add_document("mine", "keep me")  # a server already created "default"
    before = {k: v for k, v in target.objects[BUCKET].items() if not k.startswith(core.PROBE_PREFIX)}
    with pytest.raises(bk.BackupError, match="exist already: default"):
        bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    after = {k: v for k, v in target.objects[BUCKET].items() if not k.startswith(core.PROBE_PREFIX)}
    assert after == before


def test_replace_swaps_an_index_that_a_running_store_then_reloads(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    target = FakeMinioClient()
    running = _text_store(target)
    running.add_document("mine", "replaced soon")
    assert running.get_document("mine") is not None
    bk.restore(target, BUCKET, tmp_path / "b", only=["default"], replace=True, **QUIET)
    assert running.get_document("mine") is None
    assert running.count_documents() == 10
    running.add_document("after", "writes still work")
    assert running.count_documents() == 11


def test_only_restores_the_named_indexes_and_their_vector_buckets(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    target = FakeMinioClient()
    assert bk.restore(target, BUCKET, tmp_path / "b", only=["media/movies"], **QUIET) == ["media/movies"]
    svc = S3VectorsService(target, compaction="off")
    assert [b["vectorBucketName"] for b in svc.list_vector_buckets({})["vectorBuckets"]] == ["media"]
    assert _text_store(target).list_indexes() == ["default"]  # only the always-present default
    with pytest.raises(bk.BackupError, match="not in this backup: nope"):
        bk.restore(target, BUCKET, tmp_path / "b", only=["nope"], **QUIET)


def test_dry_run_checks_and_writes_nothing(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    target = FakeMinioClient()
    lines = []
    bk.restore(target, BUCKET, tmp_path / "b", dry_run=True, log=lines.append)
    assert "would restore papers" in lines
    assert not [k for k in target.objects.get(BUCKET, {}) if not k.startswith(core.PROBE_PREFIX)]


@pytest.mark.parametrize("damage", ["truncate", "flip", "delete"])
def test_a_damaged_backup_is_refused_before_anything_is_written(tmp_path, damage):
    source = FakeMinioClient()
    _fill(source)
    catalog = bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    seg = next(k for k in catalog["files"] if k.endswith(".seg"))
    path = tmp_path / "b" / seg
    if damage == "truncate":
        path.write_bytes(path.read_bytes()[:-1])
    elif damage == "flip":
        blob = bytearray(path.read_bytes())
        blob[-1] ^= 1
        path.write_bytes(bytes(blob))
    else:
        path.unlink()
    target = FakeMinioClient()
    with pytest.raises(bk.BackupError, match="damaged|missing"):
        bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    assert not [k for k in target.objects.get(BUCKET, {}) if not k.startswith(core.PROBE_PREFIX)]


def test_unfinished_or_foreign_directories_are_refused(tmp_path):
    with pytest.raises(bk.BackupError, match="no backup.json"):
        bk.restore(FakeMinioClient(), BUCKET, tmp_path, **QUIET)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "file").write_text("hi")
    with pytest.raises(bk.BackupError, match="isn't empty"):
        bk.backup(FakeMinioClient(), BUCKET, tmp_path / "x", **QUIET)
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / bk.CATALOG).write_text(json.dumps({"format": 99}))
    with pytest.raises(bk.BackupError, match="format 99"):
        bk.restore(FakeMinioClient(), BUCKET, tmp_path / "y", **QUIET)


def test_vector_buckets_being_deleted_are_left_out(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    key = f"{bk.REGISTRY_PREFIX}empty.json"
    entry = json.loads(source.objects[BUCKET][key])
    source.objects[BUCKET][key] = json.dumps({**entry, "state": "deleting"}).encode()
    catalog = bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    assert catalog["vector_buckets"] == ["media"]


def test_unmigrated_older_layouts_are_reported_not_copied(tmp_path):
    source = FakeMinioClient()
    _text_store(source).add_document("x", "y")  # default: migrated, has a manifest
    objects = source.objects[BUCKET]
    objects[core.legacy_v3_key("old")] = b"S3VAH-IDX\x03..."  # never used since the upgrade
    objects[core.legacy_v3_key("default")] = b"leftover"  # default's, already migrated
    objects[core.LEGACY_V2_INDEX_OBJ] = b"leftover"  # likewise
    lines = []
    catalog = bk.backup(source, BUCKET, tmp_path / "b", log=lines.append)
    assert catalog["skipped_legacy"] == ["indexes/old.v3.bin"]
    assert any("not yet migrated: indexes/old.v3.bin" in line for line in lines)


def test_an_unmigrated_default_index_is_reported():
    client = FakeMinioClient()
    b = bk._Bucket(client, BUCKET)
    client.objects[BUCKET]["faiss.index"] = b"v1"
    client.objects[BUCKET]["index.ids.json"] = b"[]"
    assert bk._legacy_objects(b) == ["faiss.index", "index.ids.json"]


def test_a_restored_s3vectors_index_answers_queries(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, tmp_path / "b", **QUIET)
    target = FakeMinioClient()
    bk.restore(target, BUCKET, tmp_path / "b", **QUIET)
    svc = S3VectorsService(target, compaction="off")
    got = svc.query_vectors({"vectorBucketName": "media", "indexName": "movies", "topK": 1,
                             "queryVector": {"float32": list(np.array([0.2, 0.8, 0.0]))}, "returnMetadata": True})
    assert got["vectors"][0]["key"] == "alien" and got["vectors"][0]["metadata"] == {"year": 1979}


# -- incremental backups, streaming, saved graphs ---------------------------------------------


def _segment_gets(client):
    return sum(n for k, n in client.get_counts.items() if k.endswith(".seg"))


def test_an_incremental_backup_downloads_only_new_segments_and_stands_alone(tmp_path):
    client = FakeMinioClient()
    store, _ = _fill(client)
    first = bk.backup(client, BUCKET, tmp_path / "first", **QUIET)
    store.add_document("later", "added after the first backup", index="papers")
    before = _segment_gets(client)
    second = bk.backup(client, BUCKET, tmp_path / "second", base=tmp_path / "first", **QUIET)
    new_segments = set(second["files"]) - set(first["files"])
    assert {k for k in new_segments if k.endswith(".seg")}
    assert _segment_gets(client) - before == sum(1 for k in new_segments if k.endswith(".seg"))  # only those
    assert second["bytes_linked"] > 0 and second["bytes_downloaded"] == sum(
        second["files"][k]["bytes"] for k in new_segments if k.endswith(".seg"))
    shared = next(k for k in second["files"] if k.endswith(".seg") and k in first["files"])
    assert (tmp_path / "first" / shared).stat().st_ino == (tmp_path / "second" / shared).stat().st_ino  # linked
    # The second backup is complete without the first.
    import shutil

    shutil.rmtree(tmp_path / "first")
    fresh = FakeMinioClient()
    bk.restore(fresh, BUCKET, tmp_path / "second", **QUIET)
    assert _snapshot(fresh) == _snapshot(client)


def test_a_base_on_another_disk_is_copied_and_a_missing_file_downloaded(tmp_path, monkeypatch):
    client = FakeMinioClient()
    _fill(client)
    first = bk.backup(client, BUCKET, tmp_path / "first", **QUIET)
    gone = next(k for k in first["files"] if k.endswith(".seg"))
    (tmp_path / "first" / gone).unlink()

    def no_links(*_):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(bk.os, "link", no_links)
    second = bk.backup(client, BUCKET, tmp_path / "second", base=tmp_path / "first", **QUIET)
    assert second["bytes_downloaded"] == first["files"][gone]["bytes"]  # just the one that went missing
    kept = next(k for k in first["files"] if k.endswith(".seg") and k != gone)
    assert (tmp_path / "second" / kept).stat().st_ino != (tmp_path / "first" / kept).stat().st_ino  # copied
    fresh = FakeMinioClient()
    bk.restore(fresh, BUCKET, tmp_path / "second", **QUIET)
    assert _snapshot(fresh) == _snapshot(client)


def test_a_bad_base_is_refused_before_anything_is_written(tmp_path):
    client = FakeMinioClient()
    _fill(client)
    with pytest.raises(bk.BackupError, match="not a backup"):
        bk.backup(client, BUCKET, tmp_path / "new", base=tmp_path, **QUIET)
    bk.backup(client, BUCKET, tmp_path / "one", **QUIET)
    with pytest.raises(bk.BackupError, match="not the base backup.s"):
        bk.backup(client, BUCKET, tmp_path / "one", base=tmp_path / "one", **QUIET)


def test_segments_are_streamed_not_read_whole(tmp_path, monkeypatch):
    client = FakeMinioClient()
    _fill(client)
    reads = []
    real = bk._Bucket.get

    def get(self, key):
        reads.append(key)
        return real(self, key)

    monkeypatch.setattr(bk._Bucket, "get", get)
    monkeypatch.setattr(bk, "CHUNK_BYTES", 7)
    catalog = bk.backup(client, BUCKET, tmp_path / "b", **QUIET)
    assert not [k for k in reads if k.endswith(".seg")]
    for key, info in catalog["files"].items():
        assert info["md5"] == hashlib.md5((tmp_path / "b" / key).read_bytes()).hexdigest()


def test_saved_graphs_can_be_backed_up_so_restored_indexes_dont_build(tmp_path, monkeypatch):
    from vectorstore import vectors

    monkeypatch.setattr(vectors, "MIN_GRAPH_VECTORS", 20)
    client = FakeMinioClient()
    store = _text_store(client)
    store.create_index("big", search={"mode": "approximate"})
    store.add_documents([(f"d{i}", f"approximate doc {i}", {}) for i in range(60)], index="big")
    without = bk.backup(client, BUCKET, tmp_path / "plain", **QUIET)
    catalog = bk.backup(client, BUCKET, tmp_path / "with", graphs=True, **QUIET)
    [entry] = [e for e in catalog["indexes"] if e["name"] == "big"]
    assert entry["graph"].startswith(core.GRAPH_PREFIX) and entry["graph"] in catalog["files"]
    assert not any(k.startswith(core.GRAPH_PREFIX) for k in without["files"])
    fresh = FakeMinioClient()
    bk.restore(fresh, BUCKET, tmp_path / "with", only=["big"], **QUIET)
    restored = _text_store(fresh)
    assert restored.search("approximate doc 7", index="big", top_k=1) == ["d7"]
    with restored._lock:
        assert restored._ensure("big").state.vectors.graph_builds == 0  # started from the restored graph


def test_the_cli_takes_a_base_and_graphs(tmp_path, monkeypatch, capsys):
    from s3_vectors_at_home import cli

    client = FakeMinioClient()
    _fill(client)
    monkeypatch.setattr(cli, "client_from_env", lambda: client)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "backup", str(tmp_path / "a")])
    cli.main()
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "backup", str(tmp_path / "b"), "--base", str(tmp_path / "a"),
                                     "--graphs"])
    cli.main()
    out = capsys.readouterr().out
    assert "Downloaded 0 bytes; took" in out
    assert json.loads((tmp_path / "b" / "backup.json").read_text())["graphs"] is True


# -- backups in a bucket (s3://) --------------------------------------------------------------


def _segments(catalog):
    return [k for k in catalog["files"] if k.endswith(".seg")]


def test_a_backup_in_a_bucket_round_trips(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    catalog = bk.backup(source, BUCKET, "s3://backups/nightly/1", **QUIET)
    keys = set(source.objects["backups"])  # made, as it didn't exist
    assert keys == {f"nightly/1/{k}" for k in catalog["files"]} | {f"nightly/1/{bk.CATALOG}"}
    target = FakeMinioClient()
    target.make_bucket("backups")
    target.objects["backups"] = dict(source.objects["backups"])  # the backup bucket, elsewhere
    assert sorted(bk.restore(target, BUCKET, "s3://backups/nightly/1/", **QUIET)) == [
        "ann", "default", "media/movies", "papers"]
    assert _snapshot(target) == _snapshot(source)


def test_an_incremental_backup_in_a_bucket_copies_inside_the_store(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    first = bk.backup(source, BUCKET, "s3://backups/a", **QUIET)
    _text_store(source).add_document("new", "a new doc")
    gets = dict(source.get_counts)
    second = bk.backup(source, BUCKET, "s3://backups/b", base="s3://backups/a", **QUIET)
    new = set(_segments(second)) - set(_segments(first))
    assert len(new) == 1 and second["bytes_downloaded"] == second["files"][new.pop()]["bytes"]
    copied = {src_key for _, src_key, _, _ in source.copies}
    assert copied == {f"a/{k}" for k in _segments(first) if k in second["files"]}
    assert all(source.get_counts.get(k, 0) == gets.get(k, 0) for k in _segments(first))  # none downloaded again
    assert second["base"] == "s3://backups/a" and second["bytes_linked"] > 0
    target = FakeMinioClient()
    target.make_bucket("backups")
    target.objects["backups"] = {k: v for k, v in source.objects["backups"].items() if k.startswith("b/")}
    bk.restore(target, BUCKET, "s3://backups/b", **QUIET)  # stands alone: a/ isn't there
    assert _snapshot(target) == _snapshot(source)


def test_a_bucket_backup_refuses_a_used_prefix_its_own_bucket_and_a_mixed_base(tmp_path):
    source = FakeMinioClient()
    _fill(source)
    bk.backup(source, BUCKET, "s3://backups/a", **QUIET)
    with pytest.raises(bk.BackupError, match="s3://backups/a isn't empty: back up to a new prefix"):
        bk.backup(source, BUCKET, "s3://backups/a", **QUIET)
    with pytest.raises(bk.BackupError, match="isn't empty"):
        bk.backup(source, BUCKET, "s3://backups", **QUIET)  # the whole bucket
    with pytest.raises(bk.BackupError, match="another bucket than 'vectors'"):
        bk.backup(source, BUCKET, f"s3://{BUCKET}/backups", **QUIET)
    with pytest.raises(bk.BackupError, match="must both be directories, or both s3://"):
        bk.backup(source, BUCKET, "s3://backups/b", base=tmp_path, **QUIET)
    with pytest.raises(bk.BackupError, match="name a bucket"):
        bk.backup(source, BUCKET, "s3:///x", **QUIET)
    with pytest.raises(bk.BackupError, match="has no backup.json"):
        bk.restore(source, BUCKET, "s3://backups/none", **QUIET)
    assert "b/backup.json" not in source.objects["backups"]


def test_a_damaged_bucket_backup_is_refused_before_anything_is_written(monkeypatch):
    source = FakeMinioClient()
    _fill(source)
    catalog = bk.backup(source, BUCKET, "s3://backups/a", **QUIET)
    [seg, *_] = _segments(catalog)
    held = source.objects["backups"]
    target = FakeMinioClient()
    target.make_bucket("backups")
    target.objects["backups"] = dict(held)
    target.objects["backups"][f"a/{seg}"] = held[f"a/{seg}"][:-1] + b"?"  # same size, other bytes
    with pytest.raises(bk.BackupError, match="is damaged"):
        bk.restore(target, BUCKET, "s3://backups/a", **QUIET)
    del target.objects["backups"][f"a/{seg}"]
    with pytest.raises(bk.BackupError, match="is missing"):
        bk.restore(target, BUCKET, "s3://backups/a", **QUIET)
    assert BUCKET not in target.objects or not any(k.startswith("indexes/") for k in target.objects[BUCKET])


def test_big_objects_go_in_parts_and_are_checked_by_reading_them(monkeypatch):
    monkeypatch.setattr(bk, "PART_BYTES", 64)  # every segment more than one part
    source = FakeMinioClient()
    _fill(source)
    catalog = bk.backup(source, BUCKET, "s3://backups/a", **QUIET)
    big = [k for k in _segments(catalog) if catalog["files"][k]["bytes"] > 64]
    assert big and all(("backups", f"a/{k}") in source.multipart for k in big)
    reads = dict(source.get_counts)
    bk.restore(source, BUCKET, "s3://backups/a", only=["papers"], replace=True, **QUIET)  # verifies, then reads
    assert all(source.get_counts[f"a/{k}"] - reads.get(f"a/{k}", 0) == 2 for k in big
               if k.startswith("segments/papers/"))


def test_backups_can_go_to_another_object_store(monkeypatch):
    source, offsite = FakeMinioClient(), FakeMinioClient()
    _fill(source)
    made = []

    def minio(endpoint, access_key, secret_key, secure):
        made.append((endpoint, access_key, secret_key, secure))
        return offsite

    monkeypatch.setattr(bk, "Minio", minio)
    monkeypatch.setenv("S3VAH_BACKUP_ENDPOINT", "offsite:9000")
    monkeypatch.setenv("S3VAH_BACKUP_ACCESS_KEY", "k")
    with pytest.raises(bk.BackupError, match="set S3VAH_BACKUP_SECRET_KEY too"):
        bk.backup(source, BUCKET, "s3://vectors/x", **QUIET)
    monkeypatch.setenv("S3VAH_BACKUP_SECRET_KEY", "s")
    monkeypatch.setenv("S3VAH_BACKUP_SECURE", "true")
    bk.backup(source, BUCKET, "s3://vectors/x", **QUIET)  # the same bucket name is fine on another store
    assert made[-1] == ("offsite:9000", "k", "s", True)
    assert "x/backup.json" in offsite.objects["vectors"] and not source.copies
    fresh = FakeMinioClient()
    bk.restore(fresh, BUCKET, "s3://vectors/x", **QUIET)
    assert _snapshot(fresh) == _snapshot(source)


def test_the_cli_backs_up_to_and_restores_from_a_bucket(monkeypatch, capsys):
    from s3_vectors_at_home import cli

    client = FakeMinioClient()
    _fill(client)
    monkeypatch.setattr(cli, "client_from_env", lambda: client)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "backup", "s3://backups/one"])
    cli.main()
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "restore", "s3://backups/one", "--dry-run", "--replace"])
    cli.main()
    out = capsys.readouterr().out
    assert "to s3://backups/one" in out and "Would restore 4 index(es)" in out
