"""Local gate for the Kaggle installer.

The scoring smoke is a separate command. This file checks the failure that the
smoke cannot see: pip must not be asked to install fast-plaid or torch.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_nfcorpus.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("kaggle_nfcorpus", SCRIPT)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    runner = load_runner()
    runner.assert_install_plan()
    runner.require_same_torch("2.11.0+cu130\n1\n", "2.11.0+cu130\n1\n")
    try:
        runner.require_same_torch("2.11.0+cu130\n1\n", "2.9.0+cu128\n1\n")
    except SystemExit as exc:
        if "2.9.0+cu128" not in str(exc):
            raise
    else:
        raise SystemExit("a torch downgrade was accepted")
    before = runner.probe_code(True, False)
    after = runner.probe_code(True, True)
    if "import torchvision" not in before or "pylate" in before:
        raise SystemExit("pre-install probe must check torchvision and must not import pylate")
    if "from pylate.models.colbert import ColBERT" not in after:
        raise SystemExit("post-install probe must import pylate")
    if "import torchvision" in runner.probe_code(False, False):
        raise SystemExit("CPU probe must not require torchvision")
    print("install plan PASS")
    if "--probe" in sys.argv:
        has_vision = runner.torchvision_imports()
        print("before", runner.torch_report(has_vision, False).replace("\n", " "))
        print("after", runner.torch_report(has_vision, True).replace("\n", " "))
        print("import probe PASS")


if __name__ == "__main__":
    main()
