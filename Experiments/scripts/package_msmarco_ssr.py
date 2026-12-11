"""Split, checksum and restore the shared index without an unsplit tar copy."""

import argparse
from contextlib import closing
import gzip
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

from Experiments.scripts import build_msmarco_ssr as build
from Experiments.scripts import prepare_msmarco_ssr as prep

LAYOUT = "msmarco-ssr-tok-tar-gzip-parts-v1"
PART_BYTES = 512 << 20
BUFFER = 4 << 20


class PartsWriter:
    def __init__(self, path, limit):
        self.path, self.limit = path, limit
        self.file, self.used, self.names = None, 0, []

    def write(self, data):
        data = memoryview(data)
        total = len(data)
        while data:
            if self.file is None or self.used == self.limit:
                self.close()
                name = f"index.part{len(self.names):05d}.bin"
                self.names.append(name)
                self.file, self.used = (self.path / name).open("wb"), 0
            n = min(len(data), self.limit - self.used)
            self.file.write(data[:n])
            self.used += n
            data = data[n:]
        return total

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class PartsReader:
    def __init__(self, names):
        self.names = iter(names)
        self.file = None

    def read(self, n):
        chunks = bytearray()
        while len(chunks) < n:
            if self.file is None:
                path = next(self.names, None)
                if path is None:
                    break
                self.file = path.open("rb")
            data = self.file.read(n - len(chunks))
            if not data:
                self.close()
            chunks.extend(data)
        return bytes(chunks)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def pack(root, dest, *, target_part_bytes=PART_BYTES):
    if target_part_bytes < 1:
        raise ValueError("package part size must be positive")
    manifest = build.verify(root)
    if dest.exists():
        existing = verify_package(dest)
        if existing["manifest_sha256"] != prep.sha256(root / "manifest.json"):
            raise ValueError("existing package does not match the index")
        return existing
    with prep.publish_dir(dest) as tmp:
        with closing(PartsWriter(tmp, target_part_bytes)) as stream:
            # Compress sequentially at level 1; temporary disk is just the final parts.
            with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1, mtime=0) as zipped, \
                    tarfile.open(fileobj=zipped, mode="w|", bufsize=BUFFER) as archive:
                for name in build.artifact_files(root, manifest):
                    source = root / name
                    info = tarfile.TarInfo(name)
                    info.size = source.stat().st_size
                    with source.open("rb") as file:
                        archive.addfile(info, file)
        parts = [{"name": name, "bytes": (tmp / name).stat().st_size, "sha256": prep.sha256(tmp / name)}
                 for name in stream.names]
        payload = {
            "layout": LAYOUT, "manifest_sha256": prep.sha256(root / "manifest.json"),
            "n_docs": manifest["n_docs"], "slice_sha256": manifest["identity"]["slice_sha256"],
            "parts": parts, "total_bytes": sum(part["bytes"] for part in parts),
        }
        prep.write_json(tmp / "package.json", payload)
    return payload


def verify_package(path):
    meta = prep.read_json(path / "package.json")
    if meta["layout"] != LAYOUT or not meta["parts"]:
        raise ValueError("unknown or empty multipart index")
    for i, part in enumerate(meta["parts"]):
        name = f"index.part{i:05d}.bin"
        file = path / name
        if (part["name"] != name or file.stat().st_size != part["bytes"]
                or prep.sha256(file) != part["sha256"]):
            raise ValueError(f"part digest or order mismatch: {name}")
    if sum(p["bytes"] for p in meta["parts"]) != meta["total_bytes"]:
        raise ValueError("incorrect package total size")
    return meta


def restore(package, dest):
    meta = verify_package(package)
    if dest.exists():
        manifest = build.verify(dest)
        if prep.sha256(dest / "manifest.json") != meta["manifest_sha256"]:
            raise ValueError("existing artifact does not match the package manifest")
        return manifest
    with prep.publish_dir(dest) as tmp:
        files = set()
        with closing(PartsReader(package / p["name"] for p in meta["parts"])) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz", bufsize=BUFFER) as archive:
                for entry in archive:
                    path = PurePosixPath(entry.name)
                    if (not entry.isfile() or path.as_posix() != entry.name or entry.name in files
                            or not re.fullmatch(r"(manifest|slice)\.json|"
                                                r"(global|queries|shard-\d{7})/[\w]+\.((npy)|(json))", entry.name)):
                        raise ValueError(f"unexpected archive entry: {entry.name}")
                    files.add(entry.name)
                    out = tmp / entry.name
                    out.parent.mkdir(exist_ok=True, parents=True)
                    with archive.extractfile(entry) as source, out.open("xb") as target:
                        shutil.copyfileobj(source, target, length=BUFFER)
        if prep.sha256(tmp / "manifest.json") != meta["manifest_sha256"]:
            raise ValueError("restored manifest digest mismatch")
        manifest = build.verify(tmp)
        if files != set(build.artifact_files(tmp, manifest)):
            raise ValueError("restored artifact file set mismatch")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "restore", "verify"):
        cmd = subs.add_parser(action)
        cmd.add_argument("source", type=Path)
        if action != "verify":
            cmd.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.action == "pack":
        print(pack(args.source, args.output))
    elif args.action == "restore":
        manifest = restore(args.source, args.output)
        print(f"Restored {manifest['n_docs']:,} verified passages")
    else:
        print(verify_package(args.source))


if __name__ == "__main__":
    main()
