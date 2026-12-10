"""Install the pinned SSR stack on Kaggle and run the three-arm NFCorpus test."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kaggle_nfcorpus as environment


def experiment_command(
    *,
    python: str,
    results: Path,
    cache_dir: Path,
    device: str,
) -> list[str]:
    return [
        python,
        str(SCRIPT_DIR / "compare_representation_maxsim.py"),
        "--stage",
        "all",
        "--results",
        str(results),
        "--cache-dir",
        str(cache_dir),
        "--device",
        device,
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("plan", "smoke", "all"), default="all")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("/kaggle/working/representation_maxsim_nfcorpus.md"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/ssr_nfcorpus"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    environment.assert_install_plan()
    if args.stage == "plan":
        for command in environment.install_commands():
            print(" ".join(command))
        return
    if args.stage == "all" and not args.skip_install:
        environment.install_stack()
    environment.ensure_ssr()
    if args.stage == "smoke":
        command = [
            sys.executable,
            str(SCRIPT_DIR / "compare_representation_maxsim.py"),
            "--stage",
            "smoke",
        ]
    else:
        command = experiment_command(
            python=sys.executable,
            results=args.results,
            cache_dir=args.cache_dir,
            device=args.device,
        )
    print("+", " ".join(command), flush=True)
    subprocess.check_call(command)


if __name__ == "__main__":
    main()
