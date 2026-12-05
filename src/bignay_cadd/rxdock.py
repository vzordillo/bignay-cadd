"""Traceable RxDock execution, legacy-V2000 charge encoding, score parsing, and full-H SDF reconstruction."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem


_V2000_CHG_CODE: dict[int, int] = {
    3: 1,
    2: 2,
    1: 3,
    0: 0,
    -1: 5,
    -2: 6,
    -3: 7,
}


@dataclass(frozen=True)
class RxDockConfig:
    """Immutable configuration for an RxDock (`rbdock`) docking job.

    Attributes:
        executable: Path to the `rbdock` binary.
        receptor_prm: Path to the receptor cavity `.prm` file (with sibling `.as`).
        ligand_sdf: Path to the prepared 3D ligand `.sdf` file.
        protocol: RxDock docking protocol name (`"dock.prm"`).
        n_runs: Number of independent GA/MC/Simplex docking runs per seed.
        seed: Explicit integer random seed.
        rank_by: Cross-ligand score property (`"SCORE.INTER"` or `"SCORE"`).
    """

    executable: Path
    receptor_prm: Path
    ligand_sdf: Path
    protocol: str = "dock.prm"
    n_runs: int = 50
    seed: int = 101
    rank_by: str = "SCORE.INTER"


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the target file.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_legacy_v2000_charges(sdf_text: str) -> str:
    """Copy M  CHG formal charges into the legacy MDL V2000 atom-block charge column for RxDock.

    RDKit writes formal charges only in ``M  CHG`` lines (leaving column 37-39 as ``0``),
    whereas RxDock's ``RbtMdlFileSource`` reads formal charges from the legacy V2000
    atom-block charge code (1=+3, 2=+2, 3=+1, 5=-1, 6=-2, 7=-3). Populating the legacy
    atom-block column preserves exact pH 7.4 ionization (tetrazolates, carboxylates,
    protonated amines) inside RxDock's polar/ionic scoring function.
    """
    lines = sdf_text.splitlines()
    if len(lines) < 5:
        raise ValueError("Malformed SDF text: fewer than 5 lines.")
    n_atoms = int(lines[3][:3].strip())
    charges: dict[int, int] = {}
    for line in lines:
        if line.startswith("M  CHG"):
            parts = line.split()
            n_entries = int(parts[2])
            for k in range(n_entries):
                atom_idx = int(parts[3 + 2 * k])
                formal_q = int(parts[4 + 2 * k])
                charges[atom_idx] = formal_q

    for atom_idx, formal_q in charges.items():
        if not (1 <= atom_idx <= n_atoms):
            raise ValueError(f"M  CHG atom index {atom_idx} out of range 1..{n_atoms}.")
        if formal_q not in _V2000_CHG_CODE:
            raise ValueError(f"Unsupported formal charge {formal_q} for legacy MDL V2000 encoding.")
        line_idx = 3 + atom_idx
        row = lines[line_idx]
        if len(row) < 39:
            row = row.ljust(39)
        code = _V2000_CHG_CODE[formal_q]
        lines[line_idx] = row[:36] + f"{code:3d}" + row[39:]

    return "\n".join(lines) + "\n"


def validate_rxdock_config(cfg: RxDockConfig) -> None:
    """Validate RxDock binary, receptor `.prm`/`.as` cavity files, ligand SDF, and run settings.

    Args:
        cfg: Candidate `RxDockConfig` instance.

    Raises:
        FileNotFoundError: If the executable, `.prm`, `.as`, or ligand SDF is missing.
        ValueError: If `n_runs`, `seed`, or `rank_by` is invalid.
    """
    if not cfg.executable.is_file():
        raise FileNotFoundError(f"RxDock executable not found: {cfg.executable}")
    if not cfg.receptor_prm.is_file():
        raise FileNotFoundError(f"RxDock receptor .prm not found: {cfg.receptor_prm}")
    cavity_as = cfg.receptor_prm.with_suffix(".as")
    if not cavity_as.is_file():
        raise FileNotFoundError(f"RxDock cavity .as file not found: {cavity_as}")
    if not cfg.ligand_sdf.is_file():
        raise FileNotFoundError(f"Input ligand SDF not found: {cfg.ligand_sdf}")
    if cfg.n_runs < 1:
        raise ValueError("n_runs must be >= 1.")
    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int):
        raise ValueError("seed must be an explicit integer.")
    if cfg.rank_by not in {"SCORE.INTER", "SCORE"}:
        raise ValueError(f"Unsupported rank_by field: {cfg.rank_by!r}")


def _extract_raw_pose_coords(raw_sd_block: str) -> tuple[list[tuple[str, np.ndarray]], dict[str, str]]:
    """Parse atom symbols, 3D coordinates, and SDF data properties directly from one raw SD block."""
    lines = raw_sd_block.splitlines()
    if len(lines) < 5:
        raise ValueError("Empty or malformed SD block from RxDock.")
    n_atoms = int(lines[3][:3].strip())
    atoms: list[tuple[str, np.ndarray]] = []
    for i in range(n_atoms):
        row = lines[4 + i]
        x = float(row[0:10])
        y = float(row[10:20])
        z = float(row[20:30])
        elem = row[31:34].strip()
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"Non-finite coordinates in RxDock SD block atom {i + 1}")
        atoms.append((elem, np.array([x, y, z], dtype=float)))

    props: dict[str, str] = {}
    idx = 4 + n_atoms
    while idx < len(lines):
        line = lines[idx].strip()
        if line.startswith(">") and "<" in line and ">" in line:
            key = line.split("<", 1)[1].split(">", 1)[0]
            val_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "":
                val_lines.append(lines[idx].strip())
                idx += 1
            props[key] = "\n".join(val_lines)
        idx += 1
    return atoms, props


def _reconstruct_full_h_pose(
    template_mol_full_h: Chem.Mol,
    raw_atoms: list[tuple[str, np.ndarray]],
) -> tuple[Chem.Mol, float]:
    """Transfer RxDock heavy-atom and polar-H coordinates onto the chemically faithful template Mol.

    RxDock preserves exact heavy-atom order from the input SDF and strips nonpolar C-H hydrogens
    (united-atom nonpolar carbon vdW typing). We place exact docked heavy-atom coordinates onto
    the template heavy graph (0.0 A drift), preserve docked polar-H coordinates where attached to
    heteroatoms (N, O, S, P), and rebuild only nonpolar hydrogens geometrically with RDKit AddHs.
    """
    template_heavy = Chem.RemoveHs(Chem.Mol(template_mol_full_h))
    template_heavy_elems = [a.GetSymbol() for a in template_heavy.GetAtoms()]
    raw_heavy = [(sym, xyz) for sym, xyz in raw_atoms if sym != "H"]
    raw_hs = [xyz for sym, xyz in raw_atoms if sym == "H"]

    if len(raw_heavy) != len(template_heavy_elems):
        raise ValueError(
            f"Heavy-atom count mismatch between RxDock output ({len(raw_heavy)}) and template ({len(template_heavy_elems)})."
        )
    if [sym for sym, _ in raw_heavy] != template_heavy_elems:
        raise ValueError("Heavy-atom element sequence mismatch between RxDock output and template SDF.")

    # Place exact docked heavy-atom coordinates onto template_heavy
    heavy_mol = Chem.Mol(template_heavy)
    heavy_mol.RemoveAllConformers()
    hconf = Chem.Conformer(heavy_mol.GetNumAtoms())
    for idx, (_, xyz) in enumerate(raw_heavy):
        hconf.SetAtomPosition(idx, xyz.tolist())
    heavy_mol.AddConformer(hconf, assignId=True)

    # Reconstruct full explicit hydrogens with AddHs(addCoords=True)
    full_mol = Chem.AddHs(heavy_mol, addCoords=True)
    fconf = full_mol.GetConformer(0)

    # Snap heteroatom-attached polar hydrogens to RxDock's exact docked polar-H coordinates when unambiguous
    if raw_hs:
        used_raw_h: set[int] = set()
        for atom in full_mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                continue
            parent = atom.GetNeighbors()[0]
            if parent.GetAtomicNum() == 6:
                continue  # keep ideal RDKit nonpolar C-H
            parent_xyz = np.array(fconf.GetAtomPosition(parent.GetIdx()), dtype=float)
            # Find nearest unused raw polar H within covalent H-X bond length (< 1.35 A)
            best_j = None
            best_d = 1.35
            for j, h_xyz in enumerate(raw_hs):
                if j in used_raw_h:
                    continue
                d = float(np.linalg.norm(h_xyz - parent_xyz))
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used_raw_h.add(best_j)
                fconf.SetAtomPosition(atom.GetIdx(), raw_hs[best_j].tolist())

    # Verify zero heavy-atom coordinate drift and exact chemical identity
    re_heavy = Chem.RemoveHs(Chem.Mol(full_mol))
    re_xyz = np.asarray(re_heavy.GetConformer(0).GetPositions(), dtype=float)
    raw_xyz = np.asarray([xyz for _, xyz in raw_heavy], dtype=float)
    max_drift = float(np.max(np.linalg.norm(re_xyz - raw_xyz, axis=1)))
    if max_drift > 1e-4:
        raise AssertionError(f"Reconstructed RxDock pose drifted from raw SD heavy coords: {max_drift:.6f} A")

    expected_smi = Chem.MolToSmiles(template_heavy, isomericSmiles=True)
    actual_smi = Chem.MolToSmiles(re_heavy, isomericSmiles=True)
    if actual_smi != expected_smi:
        raise ValueError(f"SMILES mismatch after RxDock pose reconstruction: {actual_smi} != {expected_smi}")
    if Chem.GetFormalCharge(full_mol) != Chem.GetFormalCharge(template_mol_full_h):
        raise ValueError("Formal charge mismatch after RxDock pose reconstruction.")

    return full_mol, round(max_drift, 6)


def _git_provenance(root: Path) -> dict[str, Any]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--short"], cwd=root, capture_output=True, text=True)
    return {
        "git_head": commit.stdout.strip() if commit.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _rel_path(target: Path, root: Path) -> str:
    try:
        return str(target.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(target.resolve())


def run_rxdock_job(
    cfg: RxDockConfig,
    job_dir: Path,
    *,
    repo_root: Path,
    job_name: str,
    keep_top_n_poses: int = 20,
) -> dict[str, Any]:
    """Execute one traceable RxDock job with legacy-V2000 charge encoding, sorted SDF export, and metadata."""
    if job_dir.exists():
        raise FileExistsError(f"RxDock job directory already exists; refusing overwrite: {job_dir}")

    validate_rxdock_config(cfg)
    job_dir.mkdir(parents=True, exist_ok=False)

    input_rxdock_sdf = job_dir / "input_rxdock.sdf"
    raw_prefix = job_dir / "raw_poses"
    raw_sd_path = job_dir / "raw_poses.sd"
    sorted_sdf_path = job_dir / "poses.sdf"
    stdout_path = job_dir / "stdout.log"
    stderr_path = job_dir / "stderr.log"
    meta_path = job_dir / "metadata.json"

    raw_input_text = cfg.ligand_sdf.read_text(encoding="utf-8")
    encoded_text = encode_legacy_v2000_charges(raw_input_text)
    with input_rxdock_sdf.open("x", encoding="utf-8") as handle:
        handle.write(encoded_text)

    template_mol = Chem.SDMolSupplier(str(cfg.ligand_sdf), removeHs=False)[0]
    if template_mol is None:
        raise ValueError(f"Could not load template ligand SDF: {cfg.ligand_sdf}")

    cmd = [
        str(cfg.executable),
        "-i",
        _rel_path(input_rxdock_sdf, repo_root),
        "-o",
        _rel_path(raw_prefix, repo_root),
        "-r",
        _rel_path(cfg.receptor_prm, repo_root),
        "-p",
        cfg.protocol,
        "-n",
        str(int(cfg.n_runs)),
        "-s",
        str(int(cfg.seed)),
    ]

    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    elapsed_s = round(time.monotonic() - started, 3)

    with stdout_path.open("x", encoding="utf-8") as handle:
        handle.write(proc.stdout)
    with stderr_path.open("x", encoding="utf-8") as handle:
        handle.write(proc.stderr)

    status = "completed" if proc.returncode == 0 and raw_sd_path.is_file() else "failed"
    parsed_scores: list[dict[str, Any]] = []
    pose_mols: list[Chem.Mol] = []
    max_heavy_drift: float | None = None
    error_message: str | None = None
    rxdock_warnings: list[str] = [
        line.strip() for line in (proc.stdout + "\n" + proc.stderr).splitlines() if "WARNING" in line or "ERROR" in line
    ]

    if status == "completed":
        try:
            raw_text = raw_sd_path.read_text(encoding="utf-8")
            blocks = [b.strip("\n") for b in raw_text.split("$$$$") if b.strip()]
            if len(blocks) != cfg.n_runs:
                raise ValueError(f"Expected {cfg.n_runs} RxDock poses in {raw_sd_path}, got {len(blocks)}")

            raw_records: list[dict[str, Any]] = []
            for run_idx, block in enumerate(blocks, start=1):
                raw_atoms, props = _extract_raw_pose_coords(block)
                score_total = float(props["SCORE"])
                score_inter = float(props["SCORE.INTER"])
                if not (math.isfinite(score_total) and math.isfinite(score_inter)):
                    raise ValueError(f"Non-finite RxDock score in run {run_idx}")
                raw_records.append(
                    {
                        "raw_run_index": run_idx,
                        "raw_atoms": raw_atoms,
                        "score_total": score_total,
                        "score_inter": score_inter,
                        "score_inter_vdw": float(props.get("SCORE.INTER.VDW", "nan")),
                        "score_inter_polar": float(props.get("SCORE.INTER.POLAR", "nan")),
                        "score_inter_repul": float(props.get("SCORE.INTER.REPUL", "nan")),
                        "score_inter_rot": float(props.get("SCORE.INTER.ROT", "nan")),
                        "score_intra": float(props.get("SCORE.INTRA", "nan")),
                        "score_restr": float(props.get("SCORE.RESTR", "nan")),
                        "score_restr_cavity": float(props.get("SCORE.RESTR.CAVITY", "nan")),
                        "score_norm": float(props.get("SCORE.norm", "nan")),
                        "score_inter_norm": float(props.get("SCORE.INTER.norm", "nan")),
                    }
                )

            sort_field = "score_inter" if cfg.rank_by == "SCORE.INTER" else "score_total"
            raw_records.sort(key=lambda r: (r[sort_field], r["score_total"], r["raw_run_index"]))

            best_total_rec = min(raw_records, key=lambda r: (r["score_total"], r["raw_run_index"]))
            keep_records = raw_records[: max(1, min(keep_top_n_poses, len(raw_records)))]
            # Always keep best_total_rec if it fell outside top-N by SCORE.INTER so both ranking criteria are inspectable
            if best_total_rec["raw_run_index"] not in {r["raw_run_index"] for r in keep_records}:
                keep_records.append(best_total_rec)

            sdf_buf = StringIO()
            writer = Chem.SDWriter(sdf_buf)
            max_drift = 0.0
            for mode_idx, rec in enumerate(keep_records, start=1):
                full_mol, drift = _reconstruct_full_h_pose(template_mol, rec["raw_atoms"])
                max_drift = max(max_drift, drift)
                full_mol.SetProp("_Name", f"{job_name}_mode_{mode_idx}")
                full_mol.SetProp("seed", str(cfg.seed))
                full_mol.SetProp("mode", str(mode_idx))
                full_mol.SetProp("raw_run_index", str(rec["raw_run_index"]))
                full_mol.SetProp("rank_by", cfg.rank_by)
                full_mol.SetProp("rxdock_score_inter", f"{rec['score_inter']:.6f}")
                full_mol.SetProp("rxdock_score_total", f"{rec['score_total']:.6f}")
                full_mol.SetProp("rxdock_score_inter_vdw", f"{rec['score_inter_vdw']:.6f}")
                full_mol.SetProp("rxdock_score_inter_polar", f"{rec['score_inter_polar']:.6f}")
                full_mol.SetProp("rxdock_score_intra", f"{rec['score_intra']:.6f}")
                full_mol.SetProp("rxdock_score_restr", f"{rec['score_restr']:.6f}")
                writer.write(full_mol)
                pose_mols.append(full_mol)
                parsed_scores.append(
                    {
                        "mode": mode_idx,
                        "raw_run_index": rec["raw_run_index"],
                        "score_inter": round(rec["score_inter"], 6),
                        "score_total": round(rec["score_total"], 6),
                        "score_inter_vdw": round(rec["score_inter_vdw"], 6),
                        "score_inter_polar": round(rec["score_inter_polar"], 6),
                        "score_inter_repul": round(rec["score_inter_repul"], 6),
                        "score_inter_rot": round(rec["score_inter_rot"], 6),
                        "score_intra": round(rec["score_intra"], 6),
                        "score_restr": round(rec["score_restr"], 6),
                        "score_restr_cavity": round(rec["score_restr_cavity"], 6),
                        "score_inter_norm": round(rec["score_inter_norm"], 6),
                    }
                )
            writer.close()

            with sorted_sdf_path.open("x", encoding="utf-8") as handle:
                handle.write(sdf_buf.getvalue())
            max_heavy_drift = round(max_drift, 6)
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error_message = str(exc)
    else:
        error_message = f"RxDock exited with code {proc.returncode}"

    metadata = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "job_name": job_name,
        "engine": "rxdock",
        "status": status,
        "error": error_message,
        "command": [cmd[0] if not Path(cmd[0]).is_absolute() else _rel_path(Path(cmd[0]), repo_root), *cmd[1:]],
        "cwd": str(repo_root),
        "elapsed_seconds": elapsed_s,
        "returncode": proc.returncode,
        "rxdock_warnings": rxdock_warnings[:20],
        "os_platform": platform.platform(),
        "architecture": platform.machine(),
        **_git_provenance(repo_root),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "inputs_sha256": {
            "receptor_prm": sha256_file(cfg.receptor_prm),
            "cavity_as": sha256_file(cfg.receptor_prm.with_suffix(".as")),
            "ligand_sdf": sha256_file(cfg.ligand_sdf),
            "input_rxdock_sdf": sha256_file(input_rxdock_sdf),
        },
        "outputs": {
            "raw_sd": _rel_path(raw_sd_path, repo_root) if raw_sd_path.is_file() else None,
            "raw_sd_sha256": sha256_file(raw_sd_path) if raw_sd_path.is_file() else None,
            "sdf": _rel_path(sorted_sdf_path, repo_root) if sorted_sdf_path.is_file() else None,
            "sdf_sha256": sha256_file(sorted_sdf_path) if sorted_sdf_path.is_file() else None,
            "stdout_log": _rel_path(stdout_path, repo_root),
            "stderr_log": _rel_path(stderr_path, repo_root),
            "total_runs": cfg.n_runs,
            "saved_pose_count": len(parsed_scores),
            "max_sdf_heavy_coord_drift_vs_raw_sd_angstrom": max_heavy_drift,
        },
        "scores": parsed_scores,
    }
    with meta_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")

    if status != "completed":
        raise RuntimeError(f"RxDock job {job_name} failed: {error_message}")

    return {"metadata": metadata, "pose_mols": pose_mols, "scores": parsed_scores}
