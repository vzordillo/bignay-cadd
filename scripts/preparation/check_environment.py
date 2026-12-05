"""Capture environment evidence without installing packages or running docking."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PACKAGES = ["marimo", "rdkit", "meeko", "gemmi", "numpy", "scipy", "pandas", "requests", "matplotlib", "py3Dmol", "pytest"]


def probe(args, timeout=30):
    """Probe installed package versions and import health in the active Python environment.

    Args:
        args: Input `args` value.
        timeout: Input `timeout` value.
    """
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"command": args, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"command": args, "status": "timeout", "timeout_seconds": timeout,
                "stdout": (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout,
                "stderr": (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr}


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename to preserve prior evidence.")
    report = {"schema_version": 1, "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
              "python": sys.version, "python_executable": sys.executable,
              "platform": platform.platform(), "architecture": platform.machine(), "packages": {}}
    for name in PACKAGES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        report["packages"][name] = {"version": version, "import": probe([sys.executable, "-c", f"import {name}; print('OK')"])}
        print(name, report["packages"][name]["import"].get("returncode", "timeout"), flush=True)
    report["pip_check"] = probe([sys.executable, "-m", "pip", "check"])
    report["executables"] = {name: shutil.which(name) for name in ["vina", "autodock4", "autogrid4"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
