import argparse
import json
import os
import sys

from minio.error import S3Error

from vectorstore import backup, evaluate, ingest, logs
from vectorstore.backup import BackupError
from vectorstore.core import (
    BUCKET,
    DEFAULT_INDEX,
    IndexAlreadyExistsError,
    IndexCorruptError,
    IndexNotFoundError,
    IndexWriteConflictError,
    NameTakenError,
    client_from_env,
    get_store,
    parse_expiry,
)
from vectorstore.embedding import (
    ModelUnavailableError,
    available_models,
    default_model_from_env,
)


def _json_arg(value: str, what: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"--{what} is not valid JSON: {e}") from None


def cmd_upload(args):
    metadata = _json_arg(args.metadata, "metadata") if args.metadata else None
    expiry = parse_expiry(args.expires_at, args.ttl)
    get_store().add_document(args.doc_id, args.text, metadata, index=args.index, expires_at=expiry)
    print(f"Uploaded {args.doc_id}")


def cmd_bulk_upload(args):
    f = sys.stdin if args.file == "-" else open(args.file, encoding="utf-8")  # noqa: SIM115 -- closed below
    try:
        first = f.read(1)
        while first.isspace():
            first = f.read(1)
        if first != "[":  # not one JSON list: JSON Lines, streamed
            _bulk_upload_lines(args, first, f)
            return
        if args.skip_lines:
            raise ValueError("--skip-lines applies to JSON Lines files, not a JSON list")
        docs = json.loads(first + f.read())
    finally:
        if f is not sys.stdin:
            f.close()
    if not isinstance(docs, list) or not all(
        isinstance(d, dict) and "doc_id" in d and "text" in d for d in docs
    ):
        raise ValueError("bulk file must be a JSON list of {doc_id, text[, metadata, expires_at, ttl_seconds]} objects")
    try:
        entries = [(d["doc_id"], d["text"], d.get("metadata"), parse_expiry(d.get("expires_at"), d.get("ttl_seconds")))
                   for d in docs]
        count = get_store().add_documents(entries, index=args.index)
    except ValueError as e:
        raise ValueError(f"{e} (nothing was uploaded)") from None
    print(f"Bulk uploaded {count} documents.")


def _bulk_upload_lines(args, first: str, f):
    def lines():
        rest = f.readline()
        if first or rest:
            yield first + rest
        yield from f

    shown = []

    def progress(read, uploaded):
        print(f"\r{read:,} lines, {uploaded:,} documents", end="", file=sys.stderr, flush=True)
        shown.append(True)

    def end_progress():
        if shown:
            print(file=sys.stderr)

    try:
        got = ingest.ingest(get_store(), lines(), args.index, batch_docs=args.batch_size, skip=args.skip_lines,
                            progress=progress)
    except ingest.IngestError as e:
        end_progress()
        raise ValueError(f"{e}; to go on from there, add --skip-lines {e.through_line}") from None
    end_progress()
    print(f"Bulk uploaded {got['count']} documents.")


def cmd_search(args):
    flt = _json_arg(args.filter, "filter") if args.filter else None
    store = get_store()
    how = {"index": args.index, "filter": flt, "exact": args.exact, "mode": args.mode, "rerank": args.rerank,
           "min_score": args.min_score, "offset": args.offset, "like": args.like, "group_by": args.group_by,
           "group_size": args.group_size, "diversify": args.diversify or False}
    if args.passages:
        for r in store.search_with_scores(args.query, args.top_k, passages=True, **how):
            print(f"{r['score']:.4f}  {r['doc_id']}  [{r['span'][0]}:{r['span'][1]}]")
            print("    " + " ".join(r["passage"].split()))
    elif args.scores:
        for r in store.search_with_scores(args.query, args.top_k, **how):
            print(f"{r['score']:.4f}  {r['doc_id']}")
    else:
        print("Matches:", store.search(args.query, args.top_k, **how))


def cmd_eval(args):
    with open(args.file, encoding="utf-8") as f:
        judgments = evaluate.load_judgments(f)
    store = get_store()
    rows = [evaluate.evaluate(store, judgments, index, top_k=args.top_k, mode=mode, rerank=rerank, exact=args.exact)
            for index in args.index or [DEFAULT_INDEX] for mode in args.mode or ["vector"]
            for rerank in ([False, True] if args.rerank else [False])]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    k = args.top_k
    width = max(len("index"), *(len(r["index"]) for r in rows))
    print(f"{len(judgments)} queries, k={k}")
    print(f"{'index':<{width}}  {'mode':<8}{'rerank':<8}{f'recall@{k}':>10}{f'mrr@{k}':>9}{f'ndcg@{k}':>9}{'ms/query':>10}")
    for r in rows:
        print(f"{r['index']:<{width}}  {r['mode']:<8}{'yes' if r['rerank'] else 'no':<8}{r['recall']:>10.3f}"
              f"{r['mrr']:>9.3f}{r['ndcg']:>9.3f}{r['ms_per_query']:>10.1f}")


def cmd_facets(args):
    flt = _json_arg(args.filter, "filter") if args.filter else None
    got = get_store().facets(args.field, index=args.index, filter=flt, limit=args.limit)
    print(f"Documents: {got['documents']}")
    for field, values in got["facets"].items():
        print(f"{field}:")
        for v in values:
            print(f"  {v['count']:>8}  {json.dumps(v['value'])}")


def cmd_get(args):
    doc = get_store().get_document(args.doc_id, index=args.index)
    if doc:
        print(json.dumps(doc, indent=2))
    else:
        print("Not found.", file=sys.stderr)
        sys.exit(1)


def cmd_list(args):
    docs = get_store().list_documents(skip=args.skip, limit=args.limit, index=args.index)
    for d in docs:
        print(d["doc_id"], "-", d["text_preview"].replace("\n", " ")[:60])


def cmd_delete(args):
    if args.filter:
        count = get_store().delete_where(_json_arg(args.filter, "filter"), index=args.index)
        print(f"Deleted {count} document(s)")
        return
    if get_store().delete_document(args.doc_id, index=args.index):
        print(f"Deleted {args.doc_id}")
    else:
        print("Not found.", file=sys.stderr)
        sys.exit(1)


def cmd_update_metadata(args):
    metadata = get_store().update_metadata(
        args.doc_id, _json_arg(args.metadata, "metadata"), index=args.index, merge=args.merge
    )
    if metadata is None:
        print("Not found.", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(metadata, sort_keys=True))


def cmd_models(_args):
    models = available_models()  # no store needed: nothing to connect to or load
    default_model = default_model_from_env(models)
    for m in models.values():
        default = " (default)" if m.name == default_model else ""
        where = f"remote: {m.model_id}" if getattr(m, "url", None) else m.languages
        print(f"{m.name}{default} - {where}, up to {m.max_seq_length} tokens a chunk")


def cmd_status(args):
    store = get_store()
    print(f"Index: {args.index}")
    stats = store.index_stats(index=args.index)
    print(f"Documents: {stats['documents']} ({stats['vectors']} vectors)")
    if stats["search"] == "approximate":
        print(f"Search: approximate (graph {'ready' if stats['graph_ready'] else 'building; searching exactly meanwhile'})")
    if stats["precision"] != "float32":
        print(f"Precision: {stats['precision']} in memory")
    print(f"Segments: {stats['segments']} ({stats['bytes']:,} bytes)")
    print(f"Embedding model: {store.embedding_model_name(args.index)}")


def cmd_indexes_list(_args):
    for name in get_store().list_indexes():
        print(name)


def cmd_indexes_create(args):
    search = {"mode": "exact", "precision": args.precision}
    if args.approximate:
        search = {"mode": "approximate", "m": args.m, "ef_construction": args.ef_construction, "ef_search": args.ef_search,
                  "precision": args.precision}
    elif any(v is not None for v in (args.m, args.ef_construction, args.ef_search)):
        raise ValueError("--m, --ef-construction and --ef-search need --approximate")
    get_store().create_index(args.name, search=search, model=args.model)
    print(f"Created index {args.name}")


def cmd_indexes_compact(args):
    stats = get_store().compact(index=args.name)
    print(f"Compacted index {args.name}: {stats['documents']} documents in {stats['segments']} segment(s), {stats['bytes']:,} bytes")


def cmd_indexes_delete(args):
    get_store().delete_index(args.name)
    print(f"Deleted index {args.name}")


def cmd_reindex(args):
    search = None
    tuning = {"m": args.m, "ef_construction": args.ef_construction, "ef_search": args.ef_search}
    store = get_store()
    if args.approximate or args.exact or args.precision or any(v is not None for v in tuning.values()):
        current = store.index_info(store.resolve(args.source))["search"]
        mode = "approximate" if args.approximate else "exact" if args.exact else current["mode"]
        search = {"mode": mode, "precision": args.precision or current.get("precision", "float32")}
        if mode == "approximate":
            search.update({k: v if v is not None else current.get(k) for k, v in tuning.items()})
        elif any(v is not None for v in tuning.values()):
            raise ValueError("--m, --ef-construction and --ef-search need an approximate target")

    def progress(done, total):
        print(f"\r{done:,} / {total:,} documents", end="", file=sys.stderr, flush=True)

    result = store.reindex(args.source, args.target, model=args.model, search=search, alias=args.alias,
                           progress=progress)
    print(file=sys.stderr)
    moved = f"; alias {result['alias']} now points to it" if result["alias"] else ""
    print(f"Reindexed {result['source']} into {result['target']}: {result['documents']:,} documents "
          f"in {result['seconds']:.1f} s ({result['passes']} pass(es)){moved}")


def cmd_aliases_list(_args):
    aliases = get_store().list_aliases()
    for alias, index in aliases.items():
        print(f"{alias} -> {index}")
    if not aliases:
        print("No aliases.")


def cmd_aliases_set(args):
    get_store().set_alias(args.alias, args.index)
    print(f"Alias {args.alias} -> {args.index}")


def cmd_aliases_delete(args):
    if not get_store().delete_alias(args.alias):
        raise ValueError(f"no alias {args.alias!r}")
    print(f"Deleted alias {args.alias}")


def cmd_backup(args):
    catalog = backup.backup(client_from_env(), BUCKET, args.dir, base=args.base, graphs=args.graphs)
    total = sum(f["bytes"] for f in catalog["files"].values())
    print(f"Backed up {len(catalog['indexes'])} index(es), {total:,} bytes, to {args.dir}")
    if args.base:
        print(f"Downloaded {catalog['bytes_downloaded']:,} bytes; took {catalog['bytes_linked']:,} from {args.base}")


def cmd_restore(args):
    names = backup.restore(
        client_from_env(), BUCKET, args.dir, only=args.index, replace=args.replace, dry_run=args.dry_run
    )
    print(f"{'Would restore' if args.dry_run else 'Restored'} {len(names)} index(es)")


def build_parser() -> argparse.ArgumentParser:
    """The CLI's argument parser, every command and option (also read by
    tests/test_docs_consistency.py, which checks the docs against it)."""
    ap = argparse.ArgumentParser(description="S3 Vectors at Home CLI")
    # Every document command takes --index, after the subcommand name.
    index_opt = argparse.ArgumentParser(add_help=False)
    index_opt.add_argument("--index", default=DEFAULT_INDEX, help=f"index to use (default: {DEFAULT_INDEX})")
    subp = ap.add_subparsers(dest="cmd", required=True)

    up = subp.add_parser("upload", parents=[index_opt], help="Upload a single doc")
    up.add_argument("--doc-id", required=True)
    up.add_argument("--text", required=True)
    up.add_argument("--metadata", help='JSON object, e.g. \'{"lang": "en", "year": 2024}\'')
    expiry = up.add_mutually_exclusive_group()
    expiry.add_argument("--ttl", type=float, metavar="SECONDS", help="delete the document this many seconds from now")
    expiry.add_argument("--expires-at", metavar="TIME", help="delete the document then: ISO 8601 (UTC without a zone)")
    up.set_defaults(func=cmd_upload)

    bup = subp.add_parser("bulk-upload", parents=[index_opt], help="Bulk upload from JSON file")
    bup.add_argument("--file", required=True,
                     help="a JSON list of {doc_id, text[, metadata]}, or JSON Lines (one a line, streamed); - for stdin")
    bup.add_argument("--batch-size", type=int, default=ingest.BATCH_DOCS,
                     help=f"JSON Lines: documents embedded and written at a time (default {ingest.BATCH_DOCS})")
    bup.add_argument("--skip-lines", type=int, default=0, metavar="N",
                     help="JSON Lines: start after line N, to resume an upload that stopped there")
    bup.set_defaults(func=cmd_bulk_upload)

    s = subp.add_parser("search", parents=[index_opt], help="Search for docs by text query")
    s.add_argument("--query", help="what to search for (may be left out with --like)")
    s.add_argument("--like", metavar="DOC_ID", help="find documents like this one (with --query: like it, about that)")
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--filter", help='metadata filter as JSON, e.g. \'{"lang": "en"}\'')
    s.add_argument("--scores", action="store_true", help="Print one 'score  doc_id' line per match")
    s.add_argument("--passages", action="store_true", help="Also print each match's best-matching passage")
    s.add_argument("--exact", action="store_true", help="On an approximate index, compare against every vector")
    s.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="vector",
                   help="vector: by meaning (default); keyword: by words (BM25); hybrid: both, fused")
    s.add_argument("--rerank", action="store_true", help="Re-order the best 50 matches with a cross-encoder")
    s.add_argument("--min-score", type=float, help="Leave out matches scoring below this")
    s.add_argument("--offset", type=int, default=0, help="Skip this many of the best matches first (paging)")
    s.add_argument("--group-by", metavar="FIELD", help="Keep at most --group-size matches per value of this metadata key")
    s.add_argument("--group-size", type=int, default=1, help="With --group-by: matches per value (default 1)")
    s.add_argument("--diversify", type=float, nargs="?", const=0.5, metavar="WEIGHT",
                   help="Re-order so near-duplicates sink (MMR); WEIGHT 0-1, how much diversity counts (default 0.5)")
    s.set_defaults(func=cmd_search)

    fc = subp.add_parser("facets", parents=[index_opt], help="Count the most common values of metadata fields")
    fc.add_argument("--field", action="append", required=True, help="a metadata key; repeat for more")
    fc.add_argument("--filter", help="count only the documents matching this filter (JSON)")
    fc.add_argument("--limit", type=int, default=10, help="values per field (default 10)")
    fc.set_defaults(func=cmd_facets)

    ev = subp.add_parser("eval", help="Measure search quality (recall, MRR, nDCG) against known relevant documents")
    ev.add_argument("--file", required=True,
                    help='JSON Lines, one {"query": ..., "relevant": [doc_id, ...] or {doc_id: grade}} per line')
    ev.add_argument("--index", action="append", metavar="NAME",
                    help=f"index (or alias) to evaluate; repeat to compare indexes (default: {DEFAULT_INDEX})")
    ev.add_argument("--mode", action="append", choices=["vector", "keyword", "hybrid"],
                    help="search mode; repeat to compare modes (default: vector)")
    ev.add_argument("--rerank", action="store_true", help="Also run every configuration re-ranked, to compare")
    ev.add_argument("--exact", action="store_true", help="On an approximate index, compare against every vector")
    ev.add_argument("--top-k", type=int, default=10, help="results per query, the k of the measures (default 10)")
    ev.add_argument("--json", action="store_true", help="Print the results as JSON")
    ev.set_defaults(func=cmd_eval)

    g = subp.add_parser("get", parents=[index_opt], help="Get a document by id")
    g.add_argument("--doc-id", required=True)
    g.set_defaults(func=cmd_get)

    ls = subp.add_parser("list", parents=[index_opt], help="List documents")
    ls.add_argument("--skip", type=int, default=0)
    ls.add_argument("--limit", type=int, default=20)
    ls.set_defaults(func=cmd_list)

    d = subp.add_parser("delete", parents=[index_opt], help="Delete a document by id, or all matching a filter")
    which = d.add_mutually_exclusive_group(required=True)
    which.add_argument("--doc-id")
    which.add_argument("--filter", help="delete every document whose metadata matches this filter (JSON)")
    d.set_defaults(func=cmd_delete)

    um = subp.add_parser("update-metadata", parents=[index_opt], help="Change a document's metadata, keeping its text")
    um.add_argument("--doc-id", required=True)
    um.add_argument("--metadata", required=True, help="JSON object: the new metadata")
    um.add_argument("--merge", action="store_true", help="merge into the current metadata; a null value removes a key")
    um.set_defaults(func=cmd_update_metadata)

    subp.add_parser("models", help="List the embedding models an index can use").set_defaults(func=cmd_models)

    st = subp.add_parser("status", parents=[index_opt], help="Show status and stats")
    st.set_defaults(func=cmd_status)

    ix = subp.add_parser("indexes", help="List, create, delete or compact indexes")
    ixs = ix.add_subparsers(dest="indexes_cmd", required=True)
    ixs.add_parser("list", help="List indexes").set_defaults(func=cmd_indexes_list)
    c = ixs.add_parser("create", help="Create an index")
    c.add_argument("name")
    c.add_argument("--model", help="embedding model (see 'models'; default: S3VAH_DEFAULT_MODEL, else all-MiniLM-L6-v2)")
    c.add_argument("--approximate", action="store_true", help="Search with an HNSW graph: much faster on large indexes, not always exact")
    c.add_argument("--m", type=int, help="HNSW links per vector (4-128, default 32)")
    c.add_argument("--ef-construction", type=int, help="HNSW build-time candidate list (8-1024, default 64)")
    c.add_argument("--ef-search", type=int, help="HNSW search-time candidate list (8-4096, default 64)")
    c.add_argument("--precision", choices=["float32", "float16", "int8"], default="float32",
                   help="how vectors are held in memory: float32 (default), float16 (half), int8 (a quarter)")
    c.set_defaults(func=cmd_indexes_create)
    dl = ixs.add_parser("delete", help="Delete an index and all its documents")
    dl.add_argument("name")
    dl.set_defaults(func=cmd_indexes_delete)
    cp = ixs.add_parser("compact", help="Merge an index's segments and reclaim space from overwritten/deleted docs")
    cp.add_argument("name", nargs="?", default=DEFAULT_INDEX)
    cp.set_defaults(func=cmd_indexes_compact)

    rx = subp.add_parser("reindex", help="Copy an index into a new one, embedding every document again")
    rx.add_argument("source", help="the index (or alias) to copy")
    rx.add_argument("target", help="the new index")
    rx.add_argument("--model", help="the new index's embedding model (default: the source's)")
    how = rx.add_mutually_exclusive_group()
    how.add_argument("--approximate", action="store_true", help="the new index searches approximately")
    how.add_argument("--exact", action="store_true", help="the new index searches exactly")
    rx.add_argument("--m", type=int)
    rx.add_argument("--ef-construction", type=int)
    rx.add_argument("--ef-search", type=int)
    rx.add_argument("--precision", choices=["float32", "float16", "int8"])
    rx.add_argument("--alias", help="point this alias at the new index once it has caught up")
    rx.set_defaults(func=cmd_reindex)

    al = subp.add_parser("aliases", help="List, set or delete index aliases")
    als = al.add_subparsers(dest="aliases_cmd", required=True)
    als.add_parser("list", help="List aliases").set_defaults(func=cmd_aliases_list)
    a = als.add_parser("set", help="Point an alias at an index (creating or moving it)")
    a.add_argument("alias")
    a.add_argument("index")
    a.set_defaults(func=cmd_aliases_set)
    a = als.add_parser("delete", help="Delete an alias (its index stays)")
    a.add_argument("alias")
    a.set_defaults(func=cmd_aliases_delete)

    bk = subp.add_parser("backup", help="Back up every index (text API and S3 Vectors) to a new local directory, or a bucket")
    bk.add_argument("dir", help="directory to create (or an empty one), or s3://BUCKET/PREFIX (an empty prefix)")
    bk.add_argument("--base", metavar="DIR",
                    help="an earlier backup (of the same kind): take the segments it has from it, copy only the rest")
    bk.add_argument("--graphs", action="store_true",
                    help="also copy approximate indexes' saved graphs, so restored indexes needn't build them")
    bk.set_defaults(func=cmd_backup)
    rs = subp.add_parser("restore", help="Restore indexes from a backup directory")
    rs.add_argument("dir", help="a directory or s3://BUCKET/PREFIX made by 'backup'")
    rs.add_argument("--index", action="append", metavar="NAME",
                    help="restore only this index (repeatable); S3 Vectors indexes are BUCKET/INDEX")
    rs.add_argument("--replace", action="store_true", help="overwrite indexes that exist already")
    rs.add_argument("--dry-run", action="store_true", help="check the backup and report what would be restored")
    rs.set_defaults(func=cmd_restore)
    return ap


def main():
    # A CLI run is over in seconds: building an approximate index's graph
    # would only make it wait at exit. Its searches are exact instead.
    os.environ.setdefault("S3VAH_GRAPH_BUILD", "off")
    # Warnings and errors only, on stderr (S3VAH_LOG_LEVEL=INFO shows more):
    # stdout is the command's output.
    try:
        logs.configure(default_level="WARNING")
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (
        ValueError,
        IndexNotFoundError,
        IndexAlreadyExistsError,
        IndexWriteConflictError,
        IndexCorruptError,
        BackupError,
        ModelUnavailableError,
        NameTakenError,
    ) as e:
        msg = {
            IndexNotFoundError: f"index {e.args[0]!r} not found",
            IndexAlreadyExistsError: f"index {e.args[0]!r} already exists",
        }.get(type(e), str(e))
        print(f"Error: {msg}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:  # a missing file, or the object store unreachable
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except S3Error as e:
        print(f"Error: object store refused the request: {e.code}: {e.message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
