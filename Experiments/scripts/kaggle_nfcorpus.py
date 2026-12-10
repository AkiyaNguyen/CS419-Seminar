"""Install the retrieval stack without replacing the machine torch, then run one NFCorpus comparison.

``pylate`` depends on ``fast-plaid``, and that package requires ``torch<=2.7``.
A normal ``pip install pylate`` on a Kaggle image that already has torch 2.11
therefore downgrades torch and leaves the matching torchvision behind. Importing
transformers then crashes in ``torchvision::nms``. This runner installs pylate
with ``--no-deps`` and never asks pip for ``fast-plaid`` or ``torch``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SSR_ROOT = REPO_ROOT / "external" / "SSR"
SSR_REPO = "https://github.com/Y-Research-SBU/SSR.git"
SSR_COMMIT = "423d61784ff8200ecb3f83b539fa111d45d604a7"

# Installed without dependency resolution so fast-plaid's torch cap is not applied.
NO_DEPS = ("pylate==1.5.0",)
# Direct dependencies of pylate 1.5.0 except fast-plaid and fastkmeans, plus the eval extras.
DEPS = (
    "sentence-transformers==5.3.0",
    "datasets>=2.20.0",
    "accelerate>=0.31.0",
    "pandas>=2.2.1",
    "transformers>=4.41.0,<=5.3.0",
    "ujson==5.10.0",
    "ninja==1.11.1.4",
    "numba",
    "mteb",
)
FROZEN = ("torch", "torchvision", "torchaudio")


def package_name(spec: str) -> str:
    for mark in ("==", ">=", "<=", ">", "<", "~=", "!="):
        if mark in spec:
            return spec.split(mark, 1)[0]
    return spec


def install_commands() -> list[list[str]]:
    """Pip commands for a machine that already has a CUDA torch installed."""
    python = sys.executable
    return [
        [python, "-m", "pip", "install", "--no-deps", *NO_DEPS],
        [
            python,
            "-m",
            "pip",
            "install",
            "--upgrade-strategy",
            "only-if-needed",
            *DEPS,
        ],
    ]


def assert_install_plan() -> None:
    names = [package_name(spec) for spec in (*NO_DEPS, *DEPS)]
    if "fast-plaid" in names or "fast_plaid" in names:
        raise SystemExit("install plan must not request fast-plaid; it caps torch at 2.7")
    if any(name in FROZEN for name in names):
        raise SystemExit(f"install plan must not request {FROZEN}")
    commands = install_commands()
    if "--no-deps" not in commands[0] or "pylate==1.5.0" not in commands[0]:
        raise SystemExit("pylate must be installed with --no-deps")
    if "--upgrade-strategy" not in commands[1] or "only-if-needed" not in commands[1]:
        raise SystemExit("remaining packages must not upgrade an existing torch")


def probe_code(with_torchvision: bool, with_pylate: bool) -> str:
    vision = "import torchvision\n" if with_torchvision else ""
    pylate = "from pylate.models.colbert import ColBERT\n" if with_pylate else ""
    return (
        "import torch\n"
        "print(torch.__version__)\n"
        "print(int(torch.cuda.is_available()))\n"
        f"{vision}"
        "from transformers import PreTrainedModel\n"
        f"{pylate}"
    )


def torchvision_imports() -> bool:
    completed = subprocess.run(
        [sys.executable, "-c", "import torchvision"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return completed.returncode == 0


def torch_report(with_torchvision: bool, with_pylate: bool) -> str:
    return subprocess.check_output(
        [sys.executable, "-c", probe_code(with_torchvision, with_pylate)],
        text=True,
    ).strip()


def require_same_torch(before: str, after: str) -> None:
    before_version = before.splitlines()[0].strip()
    after_lines = after.splitlines()
    after_version = after_lines[0].strip()
    if before_version != after_version:
        raise SystemExit(f"pip changed torch from {before_version} to {after_version}")
    if len(after_lines) < 2 or after_lines[1].strip() not in {"0", "1"}:
        raise SystemExit("torch probe did not report cuda availability")


def ensure_ssr() -> None:
    if (SSR_ROOT / "ssr" / "__init__.py").is_file():
        return
    SSR_ROOT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", SSR_REPO, str(SSR_ROOT)])
    subprocess.check_call(["git", "-C", str(SSR_ROOT), "checkout", SSR_COMMIT])


def install_stack() -> None:
    assert_install_plan()
    with_torchvision = torchvision_imports()
    before = torch_report(with_torchvision, with_pylate=False)
    print("before pip", before.replace("\n", " "), "torchvision", int(with_torchvision), flush=True)
    for command in install_commands():
        print("+", " ".join(command), flush=True)
        subprocess.check_call(command)
    after = torch_report(with_torchvision, with_pylate=True)
    print("after pip", after.replace("\n", " "), flush=True)
    require_same_torch(before, after)
    if with_torchvision and not torchvision_imports():
        raise SystemExit("pip removed torchvision")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("plan", "smoke", "all"), default="all")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("/kaggle/working/index_vs_pair_maxsim.md"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/ssr_nfcorpus"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    assert_install_plan()
    if args.stage == "plan":
        for command in install_commands():
            print(" ".join(command))
        return

    if args.stage == "all" and not args.skip_install:
        install_stack()
    ensure_ssr()
    script = REPO_ROOT / "Experiments" / "scripts" / "compare_index_maxsim.py"
    command = [
        sys.executable,
        "-u",
        str(script),
        "--stage",
        "smoke" if args.stage == "smoke" else "all",
        "--results",
        str(args.results),
    ]
    if args.stage == "all":
        command.extend(
            [
                "--device",
                args.device,
                "--cache-dir",
                str(args.cache_dir),
                "--publish-dir",
                str(args.results.parent / "nfcorpus_ssr_tok"),
            ]
        )
    print("+", " ".join(command), flush=True)
    subprocess.check_call(command)


if __name__ == "__main__":
    main()
