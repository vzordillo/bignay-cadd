"""Generate deterministic AutoGrid 4.2 affinity maps for 6RZ4 (dry receptor, exact 30x30x30 A box at 0.375 A spacing)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
AUTOGIRD_BIN = ROOT / "tools" / "ad4-env" / "bin" / "autogrid4"
RECEPTOR_PDBQT = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt"
OUT_DIR = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "ad4_maps_dry"
RECORD_JSON = ROOT / "records" / "validation" / "receptor_6rz4_ad4_maps.json"

CENTER = (40.092, 28.287, 57.099)
NPTS = (80, 80, 80)  # 80 * 0.375 A = exact 30.0 A box per axis
SPACING = 0.375
RECEPTOR_TYPES = ("A", "C", "HD", "N", "NA", "OA", "SA")
LIGAND_TYPES = ("A", "Br", "C", "Cl", "F", "HD", "I", "N", "NA", "OA", "P", "S", "SA")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (OUT_DIR.exists() or RECORD_JSON.exists()):
        raise FileExistsError("AD4 maps directory or record already exists; pass --overwrite.")

    if OUT_DIR.exists() and args.overwrite:
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rec_local = OUT_DIR / "receptor_6rz4_dry.pdbqt"
    shutil.copy2(RECEPTOR_PDBQT, rec_local)

    prefix = "receptor_6rz4_dry"
    gpf_lines = [
        f"npts {NPTS[0]} {NPTS[1]} {NPTS[2]}",
        f"gridfld {prefix}.maps.fld",
        f"spacing {SPACING:.3f}",
        f"receptor_types {' '.join(RECEPTOR_TYPES)}",
        f"ligand_types {' '.join(LIGAND_TYPES)}",
        f"receptor {rec_local.name}",
        f"gridcenter {CENTER[0]:.3f} {CENTER[1]:.3f} {CENTER[2]:.3f}",
        "smooth 0.5",
    ]
    for lt in LIGAND_TYPES:
        gpf_lines.append(f"map {prefix}.{lt}.map")
    gpf_lines.append(f"elecmap {prefix}.e.map")
    gpf_lines.append(f"dsolvmap {prefix}.d.map")
    gpf_lines.append("dielectric -0.1465")

    gpf_path = OUT_DIR / f"{prefix}.gpf"
    glg_path = OUT_DIR / f"{prefix}.glg"
    gpf_path.write_text("\n".join(gpf_lines) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [str(AUTOGIRD_BIN), "-p", gpf_path.name, "-l", glg_path.name],
        cwd=OUT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"autogrid4 failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    expected_files = [f"{prefix}.{lt}.map" for lt in LIGAND_TYPES] + [
        f"{prefix}.e.map",
        f"{prefix}.d.map",
        f"{prefix}.maps.fld",
        f"{prefix}.maps.xyz",
    ]
    map_hashes: dict[str, str] = {}
    for fname in expected_files:
        fp = OUT_DIR / fname
        if not fp.is_file() or fp.stat().st_size == 0:
            raise RuntimeError(f"Expected AutoGrid4 output missing or empty: {fp}")
        map_hashes[fname] = _sha256(fp)

    rec_payload = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "receptor_6rz4_ad4_maps",
        "autogrid_executable": str(AUTOGIRD_BIN.relative_to(ROOT)),
        "autogrid_sha256": _sha256(AUTOGIRD_BIN),
        "receptor_pdbqt": str(RECEPTOR_PDBQT.relative_to(ROOT)),
        "receptor_pdbqt_sha256": _sha256(RECEPTOR_PDBQT),
        "grid_settings": {
            "center_angstrom": list(CENTER),
            "npts": list(NPTS),
            "spacing_angstrom": SPACING,
            "box_size_angstrom": [NPTS[0] * SPACING, NPTS[1] * SPACING, NPTS[2] * SPACING],
            "smooth_angstrom": 0.5,
            "dielectric": -0.1465,
            "receptor_types": list(RECEPTOR_TYPES),
            "ligand_types": list(LIGAND_TYPES),
        },
        "maps_prefix": str((OUT_DIR / prefix).relative_to(ROOT)),
        "gpf_sha256": _sha256(gpf_path),
        "glg_sha256": _sha256(glg_path),
        "map_files_sha256": map_hashes,
    }
    mode = "w" if args.overwrite else "x"
    with RECORD_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(rec_payload, handle, indent=2)

    print(f"[AD4 maps] Generated {len(expected_files)} AutoGrid 4 maps cleanly under {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
