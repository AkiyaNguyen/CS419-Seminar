"""Reproduce the MS MARCO passage dev judgment-conditioned slice."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

SOURCE = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
SOURCES = ("collection.tar.gz", "queries.tar.gz", "qrels.dev.tsv")
SOURCE_BYTES = (1035009698, 18882551, 1201626)
SOURCE_SHA256 = (
    "70667529e474322327d6441c8f7b621f2a805a7f6220897d9f80e5a8294bd62e",
    "05e4c62c9c8520cd695725340d4c990627fd1a92eb8a71b88e3c746031ba6de8",
    "a1befe0a99974b166b9e09408ccccae471fda5df4953fd6dd86ce4caac691752",
)
N_COLLECTION = 8_841_823
N_DOCS = 500_000
N_QUERIES = 100
SEED = 42
PROTOCOL = "msmarco-passage-dev-judgments-reservoir-v1"
FULL_SLICE_SHA256 = "6e6327f55bec5367e58e94bc943f3b495d5866e716ca064497234a1bd111f7b9"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def publish_dir(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".building-") as work:
        path = Path(work) / "payload"
        path.mkdir()
        yield path
        if dest.exists():
            raise FileExistsError(dest)
        path.rename(dest)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _native_id(raw):
    if not raw or not raw.isdigit() or (raw.startswith(b"0") and len(raw) != 1):
        raise ValueError(f"invalid numeric native ID: {raw!r}")
    return raw.decode("ascii")


@contextmanager
def _open_member(path, member):
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path, "r|*") as archive:
            for entry in archive:
                if Path(entry.name).name == member and entry.isfile():
                    with archive.extractfile(entry) as file:
                        yield file
                    return
            raise ValueError(f"{member} not found in {path}")
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as file:
            yield file


def _tsv(file):
    for line in file:
        key, sep, text = line.rstrip(b"\r\n").partition(b"\t")
        if not sep or not text.strip():
            raise ValueError(f"malformed TSV for native ID {key[:30]!r}")
        yield _native_id(key), text


def read_passages(path):
    with _open_member(path, "collection.tsv") as file:
        for key, text in _tsv(file):
            yield key, text.decode("utf-8")


def _selected_queries(queries, qrels, count, seed):
    texts = {}
    with _open_member(queries, "queries.dev.tsv") as file:
        for qid, raw in _tsv(file):
            if qid in texts:
                raise ValueError(f"duplicate dev query {qid}")
            texts[qid] = raw.decode("utf-8")
    labels = {}
    with _open_member(qrels, "qrels.dev.tsv") as file:
        for line in file:
            if not line.strip():
                continue
            qid, _, pid, grade = line.split()
            qid, pid, grade = _native_id(qid), _native_id(pid), int(grade)
            if qid not in texts or grade < 0:
                raise ValueError(f"invalid dev qrel for query {qid}")
            rel = labels.setdefault(qid, {})
            rel[pid] = max(grade, rel.get(pid, grade))
    eligible = sorted(qid for qid, rel in labels.items() if any(grade > 0 for grade in rel.values()))
    if not 0 < count <= len(eligible):
        raise ValueError(f"requested {count} queries from {len(eligible)} with positive judgments")
    selected = sorted(random.Random(seed).sample(eligible, count))
    return {qid: texts[qid] for qid in selected}, {qid: labels[qid] for qid in selected}, len(eligible)


def prepare(dest, collection, queries, qrels, *, n_docs=N_DOCS, n_queries=N_QUERIES,
            seed=SEED, collection_count=N_COLLECTION):
    if not 0 < n_docs <= collection_count:
        raise ValueError("invalid requested passage count")
    provenance = {
        "protocol": PROTOCOL, "n_docs": n_docs, "n_queries": n_queries, "seed": seed,
        "n_collection": collection_count, "source_names": [p.name for p in (collection, queries, qrels)],
        "source_sha256": [sha256(p) for p in (collection, queries, qrels)],
        "query_order": "lexicographic native query ID",
        "passage_order": "source collection order",
        "sampling": "CPython Random sample(seed) and Algorithm R(seed XOR 0x5EED)",
    }
    official = collection_count == N_COLLECTION and tuple(provenance["source_names"]) == SOURCES
    if official and tuple(provenance["source_sha256"]) != SOURCE_SHA256:
        raise ValueError("official MS MARCO source archive digest mismatch")
    canonical = official and (n_docs, n_queries, seed) == (N_DOCS, N_QUERIES, SEED)
    if dest.exists():
        info = read_json(dest / "slice.json")
        if (info["provenance"] != provenance or sha256(dest / "corpus.tsv") != info["slice_sha256"]
                or canonical and info["slice_sha256"] != FULL_SLICE_SHA256):
            raise ValueError("slice provenance or digest mismatch")
        return info
    texts, labels, eligible = _selected_queries(queries, qrels, n_queries, seed)
    mandatory = {int(pid) for rel in labels.values() for pid in rel}
    capacity = n_docs - len(mandatory)
    if capacity < 0:
        raise ValueError("slice is smaller than the selected query judgments")
    seen = bytearray(collection_count)
    extra = []
    rng = random.Random(seed ^ 0x5EED)
    n_extra = 0
    n_rows = 0
    with _open_member(collection, "collection.tsv") as file:
        for key, _ in _tsv(file):
            pid = int(key)
            if not 0 <= pid < collection_count:
                raise ValueError(f"native passage ID outside official dense range: {pid}")
            if seen[pid]:
                raise ValueError(f"duplicate native passage ID: {pid}")
            seen[pid] = 1
            n_rows += 1
            if pid in mandatory:
                continue
            n_extra += 1
            if n_extra <= capacity:
                extra.append(pid)
            elif capacity:
                slot = rng.randrange(n_extra)
                if slot < capacity:
                    extra[slot] = pid
    if n_rows != collection_count or not all(0 <= pid < collection_count and seen[pid] for pid in mandatory):
        raise ValueError("collection count or selected judgment passage coverage mismatch")

    selected = mandatory.union(extra)
    if len(selected) != n_docs:
        raise ValueError("reservoir did not yield the requested unique passage count")
    del extra, seen
    with publish_dir(dest) as tmp:
        with _open_member(collection, "collection.tsv") as file, (tmp / "corpus.tsv").open("wb") as out:
            for key, text in _tsv(file):
                pid = int(key)
                if pid in selected:
                    selected.remove(pid)
                    text.decode("utf-8")  # fail before publishing an invalid encoder input
                    out.write(key.encode("ascii") + b"\t" + text + b"\n")
        if selected:
            raise ValueError("collection changed between source passes")
        digest = sha256(tmp / "corpus.tsv")
        if canonical and digest != FULL_SLICE_SHA256:
            raise ValueError("canonical 500,000-passage slice digest mismatch")
        info = {
            "provenance": provenance,
            "slice_sha256": digest,
            "query_texts": texts,
            "selection": {
                "protocol": PROTOCOL, "conditioned_on_judgments": True, "positive_coverage": 1.0,
                "qrels": labels, "eligible_dev_queries": eligible, "mandatory_passages": len(mandatory),
                "distractors": capacity, "positives": sum(v > 0 for rel in labels.values() for v in rel.values()),
            },
        }
        write_json(tmp / "slice.json", info)
    return info


def download_sources(dest):
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, size in zip(SOURCES, SOURCE_BYTES):
        target = dest / name
        if not target.is_file() or target.stat().st_size != size:
            partial = target.with_suffix(target.suffix + ".partial")
            print(f"Downloading official {name} ({size:,} bytes)", flush=True)
            with urlopen(SOURCE + name, timeout=90) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=4 << 20)
            if partial.stat().st_size != size:
                raise ValueError(f"unexpected download length for {name}")
            partial.replace(target)
        paths.append(target)
    return tuple(paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="directory with the three official files")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-docs", type=int, default=N_DOCS, help="reduce only for an explicitly labeled smoke")
    parser.add_argument("--n-queries", type=int, default=N_QUERIES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    files = download_sources(args.sources) if args.download else tuple(args.sources / f for f in SOURCES)
    info = prepare(args.output, *files, n_docs=args.n_docs, n_queries=args.n_queries, seed=args.seed)
    print(f"Prepared {args.n_docs:,} passages and {args.n_queries} queries: {info['slice_sha256']}", flush=True)


if __name__ == "__main__":
    main()
