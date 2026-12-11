"""Install the pinned stack on Kaggle and save the NFCorpus SSR-tok index."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kaggle_nfcorpus as environment


def build_command(*, python: str, output: Path, cache_dir: Path, device: str) -> list[str]:
    return [
        python,
        "-u",
        str(SCRIPT_DIR / "build_nfcorpus_index.py"),
        "--output",
        str(output),
        "--cache-dir",
        str(cache_dir),
        "--device",
        device,
    ]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("plan", "all"), default="all")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/nfcorpus_ssr_index"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/ssr_nfcorpus"))
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = make_parser().parse_args()

    environment.assert_install_plan()
    if args.stage == "plan":
        for command in environment.install_commands():
            print(" ".join(command))
        return
    if not args.skip_install:
        environment.install_stack()
    environment.ensure_ssr()
    command = build_command(
        python=sys.executable,
        output=args.output,
        cache_dir=args.cache_dir,
        device=args.device,
    )
    print("+", " ".join(command), flush=True)
    subprocess.check_call(command)


if __name__ == "__main__":
    main()
