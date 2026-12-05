"""Traceable AutoDock Vina 1.2.7 execution, config rendering, score parsing, and pose export."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Any
from zoneinfo import ZoneInfo

try:
    import meeko
    from meeko import PDBQTMolecule, RDKitMolCreate

    HAS_MEEKO = True
except ImportError:
    meeko = None  # type: ignore[assignment]
    PDBQTMolecule = None  # type: ignore[assignment]
    RDKitMolCreate = None  # type: ignore[assignment]
    HAS_MEEKO = False
import numpy as np
from rdkit import Chem

from bignay_cadd.ligand import reconstruct_mols_from_pdbqt


_VINA_RESULT_RE = re.compile(
    r"^REMARK\s+VINA\s+RESULT:\s+"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$"
)
_MODEL_RE = re.compile(r"^MODEL\s+(\d+)\s*$")


@dataclass(frozen=True)
class DockingConfig:
    """Immutable configuration for an AutoDock Vina 1.2.7 (`vina` or `ad4`) job.

    Attributes:
        executable: Path to the standalone Vina 1.2.7 binary.
        receptor: Path to the prepared receptor PDBQT file.
        ligand: Path to the prepared ligand PDBQT file.
        out: Destination path for the output multi-mode PDBQT poses.
        center_x: Grid box center X coordinate in Angstroms.
        center_y: Grid box center Y coordinate in Angstroms.
        center_z: Grid box center Z coordinate in Angstroms.
        size_x: Grid box width along X in Angstroms.
        size_y: Grid box width along Y in Angstroms.
        size_z: Grid box width along Z in Angstroms.
        seed: Explicit integer random seed.
        exhaustiveness: Monte Carlo search exhaustiveness.
        num_modes: Maximum number of binding modes to output.
        energy_range: Maximum energy difference (kcal/mol) from top mode.
        cpu: Number of CPU threads per Vina invocation.
        scoring: Scoring function (`"vina"`, `"ad4"`, or `"vinardo"`).
        min_rmsd: Optional minimum RMSD filter between output modes.
        maps: Optional AutoGrid4 map prefix when running `scoring="ad4"`.
    """

    executable: Path
    receptor: Path
    ligand: Path
    out: Path
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    seed: int
    exhaustiveness: int = 32
    num_modes: int = 20
    energy_range: float = 3.0
    cpu: int = 4
    scoring: str = "vina"
    min_rmsd: float | None = None
    maps: Path | None = None


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the target file.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _maps_fld_path(maps_prefix: Path) -> Path:
    return maps_prefix.parent / f"{maps_prefix.name}.maps.fld"


def validate_docking_config(cfg: DockingConfig) -> None:
    """Validate finite geometry, positive box dimensions, inputs, and non-existing output."""
    if not cfg.executable.is_file():
        raise FileNotFoundError(f"Vina executable not found: {cfg.executable}")
    if not cfg.receptor.is_file():
        raise FileNotFoundError(f"Receptor PDBQT not found: {cfg.receptor}")
    if not cfg.ligand.is_file():
        raise FileNotFoundError(f"Ligand PDBQT not found: {cfg.ligand}")
    if cfg.out.exists():
        raise FileExistsError(f"Docking output already exists; refusing overwrite: {cfg.out}")

    coords = (cfg.center_x, cfg.center_y, cfg.center_z, cfg.size_x, cfg.size_y, cfg.size_z)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in coords):
        raise ValueError(f"Box parameters must be finite numbers: {coords}")
    if cfg.size_x <= 0.0 or cfg.size_y <= 0.0 or cfg.size_z <= 0.0:
        raise ValueError("Box sizes must all be strictly positive.")
    if cfg.scoring not in {"vina", "ad4", "vinardo"}:
        raise ValueError(f"Unsupported Vina scoring function: {cfg.scoring!r}")
    if cfg.maps is not None:
        fld_path = _maps_fld_path(cfg.maps)
        if not fld_path.is_file():
            raise FileNotFoundError(f"Affinity maps .maps.fld file not found: {fld_path}")
        if cfg.scoring == "ad4":
            for suffix in (".e.map", ".d.map"):
                aux_map = cfg.maps.parent / f"{cfg.maps.name}{suffix}"
                if not aux_map.is_file():
                    raise FileNotFoundError(f"Required AD4 map file not found: {aux_map}")
    if cfg.exhaustiveness < 1 or cfg.num_modes < 1 or cfg.cpu < 1:
        raise ValueError("exhaustiveness, num_modes, and cpu must be >= 1.")
    if not math.isfinite(float(cfg.energy_range)) or cfg.energy_range <= 0.0:
        raise ValueError("energy_range must be finite and > 0.")
    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int):
        raise ValueError("seed must be an explicit integer.")
    if cfg.min_rmsd is not None and (not math.isfinite(float(cfg.min_rmsd)) or cfg.min_rmsd <= 0.0):
        raise ValueError("min_rmsd must be finite and > 0 when set.")


def _config_path_arg(target: Path, cwd: Path) -> str:
    try:
        return str(target.resolve().relative_to(cwd.resolve()))
    except ValueError:
        return str(target.resolve())


def render_vina_config(cfg: DockingConfig, cwd: Path) -> str:
    """Render AutoDock Vina 1.2.7 TXT configuration from one validated DockingConfig."""
    validate_docking_config(cfg)
    if cfg.maps is not None:
        lines = [
            f"maps = {_config_path_arg(cfg.maps, cwd)}",
            f"ligand = {_config_path_arg(cfg.ligand, cwd)}",
            f"out = {_config_path_arg(cfg.out, cwd)}",
            f"scoring = {cfg.scoring}",
            f"exhaustiveness = {int(cfg.exhaustiveness)}",
            f"num_modes = {int(cfg.num_modes)}",
            f"energy_range = {cfg.energy_range:.6f}",
            f"cpu = {int(cfg.cpu)}",
            f"seed = {int(cfg.seed)}",
        ]
    else:
        lines = [
            f"receptor = {_config_path_arg(cfg.receptor, cwd)}",
            f"ligand = {_config_path_arg(cfg.ligand, cwd)}",
            f"out = {_config_path_arg(cfg.out, cwd)}",
            f"scoring = {cfg.scoring}",
            f"center_x = {cfg.center_x:.6f}",
            f"center_y = {cfg.center_y:.6f}",
            f"center_z = {cfg.center_z:.6f}",
            f"size_x = {cfg.size_x:.6f}",
            f"size_y = {cfg.size_y:.6f}",
            f"size_z = {cfg.size_z:.6f}",
            f"exhaustiveness = {int(cfg.exhaustiveness)}",
            f"num_modes = {int(cfg.num_modes)}",
            f"energy_range = {cfg.energy_range:.6f}",
            f"cpu = {int(cfg.cpu)}",
            f"seed = {int(cfg.seed)}",
        ]
    if cfg.min_rmsd is not None:
        lines.append(f"min_rmsd = {cfg.min_rmsd:.6f}")
    return "\n".join(lines) + "\n"


def parse_vina_pdbqt_scores(pdbqt_text: str) -> list[dict[str, Any]]:
    """Parse MODEL and REMARK VINA RESULT records strictly from Vina output PDBQT."""
    scores: list[dict[str, Any]] = []
    current_model: int | None = None
    found_result_in_model = False

    for raw_line in pdbqt_text.splitlines():
        line = raw_line.strip()
        model_match = _MODEL_RE.match(line)
        if model_match:
            if current_model is not None and not found_result_in_model:
                raise ValueError(f"MODEL {current_model} missing REMARK VINA RESULT record.")
            current_model = int(model_match.group(1))
            if current_model != len(scores) + 1:
                raise ValueError(f"Expected MODEL {len(scores) + 1}, got MODEL {current_model}.")
            found_result_in_model = False
            continue

        if line.startswith("REMARK VINA RESULT:"):
            if current_model is None:
                raise ValueError("Encountered REMARK VINA RESULT outside MODEL block.")
            if found_result_in_model:
                raise ValueError(f"Duplicate REMARK VINA RESULT inside MODEL {current_model}.")
            res_match = _VINA_RESULT_RE.match(line)
            if not res_match:
                raise ValueError(f"Malformed REMARK VINA RESULT line: {line}")
            affinity = float(res_match.group(1))
            rmsd_lb = float(res_match.group(2))
            rmsd_ub = float(res_match.group(3))
            if not (math.isfinite(affinity) and math.isfinite(rmsd_lb) and math.isfinite(rmsd_ub)):
                raise ValueError(f"Non-finite Vina result numbers in line: {line}")
            scores.append(
                {
                    "mode": current_model,
                    "affinity_kcal_mol": affinity,
                    "rmsd_lb_vs_best_pose_angstrom": rmsd_lb,
                    "rmsd_ub_vs_best_pose_angstrom": rmsd_ub,
                }
            )
            found_result_in_model = True
            continue

        if line == "ENDMDL":
            if current_model is None or not found_result_in_model:
                raise ValueError("ENDMDL encountered without preceding MODEL + REMARK VINA RESULT.")
            current_model = None
            found_result_in_model = False

    if current_model is not None:
        raise ValueError(f"Unterminated MODEL {current_model} block.")
    if not scores:
        raise ValueError("No MODEL / REMARK VINA RESULT entries found in PDBQT output.")
    return scores


def _parse_pdbqt_heavy_coords_by_model(pdbqt_text: str) -> list[np.ndarray]:
    models: list[list[list[float]]] = []
    current: list[list[float]] | None = None
    for line in pdbqt_text.splitlines():
        if line.startswith("MODEL"):
            current = []
        elif line.startswith("ENDMDL"):
            if current is None:
                raise ValueError("ENDMDL without MODEL while reading PDBQT coordinates.")
            models.append(current)
            current = None
        elif line.startswith(("ATOM  ", "HETATM")) and current is not None:
            ad4 = line[77:79].strip()
            if ad4 in {"H", "HD"}:
                continue
            current.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return [np.asarray(coords, dtype=float) for coords in models]


def export_poses_to_sdf(
    pdbqt_path: Path,
    sdf_path: Path,
    parsed_scores: list[dict[str, Any]],
    *,
    job_name: str,
    seed: int,
) -> tuple[list[Chem.Mol], float]:
    """Reconstruct chemically faithful SDF poses from Vina PDBQT via Meeko and verify score/coord parity."""
    if sdf_path.exists():
        raise FileExistsError(f"Pose SDF already exists; refusing overwrite: {sdf_path}")

    pdbqt_text = pdbqt_path.read_text(encoding="utf-8")
    if HAS_MEEKO:
        pmol = PDBQTMolecule(pdbqt_text, name=job_name, is_dlg=False, skip_typing=True)
        mols = RDKitMolCreate.from_pdbqt_mol(
            pmol,
            only_cluster_leads=False,
            keep_flexres=False,
            only_hs_with_coords=False,
        )
        if len(mols) != 1 or mols[0] is None:
            raise ValueError(f"Expected 1 reconstructed multi-conformer RDKit Mol from {pdbqt_path}, got {len(mols)}")
        multi_mol = mols[0]
        n_poses = multi_mol.GetNumConformers()
        per_pose_mols: list[Chem.Mol] | None = None
    else:
        per_pose_mols = reconstruct_mols_from_pdbqt(pdbqt_text)
        n_poses = len(per_pose_mols)
        multi_mol = None

    if n_poses != len(parsed_scores):
        raise ValueError(f"Pose count mismatch: SDF has {n_poses} conformers, PDBQT scores has {len(parsed_scores)}")

    pdbqt_heavy_models = _parse_pdbqt_heavy_coords_by_model(pdbqt_text)
    if len(pdbqt_heavy_models) != n_poses:
        raise ValueError(f"Heavy-atom MODEL count mismatch: {len(pdbqt_heavy_models)} vs {n_poses}")

    max_heavy_coord_drift = 0.0

    pose_mols: list[Chem.Mol] = []
    sdf_buffer = StringIO()
    writer = Chem.SDWriter(sdf_buffer)
    for idx, score_row in enumerate(parsed_scores):
        if multi_mol is not None:
            single = Chem.Mol(multi_mol, False, idx)
            single.GetConformer().SetId(0)
        else:
            assert per_pose_mols is not None
            single = Chem.Mol(per_pose_mols[idx])
            single.GetConformer().SetId(0)
            single.SetProp("meeko", '{"is_sidechain": false}')
        single.SetProp("_Name", f"{job_name}_mode_{score_row['mode']}")
        single.SetProp("seed", str(seed))
        single.SetProp("mode", str(score_row["mode"]))
        single.SetProp("affinity_kcal_mol", str(score_row["affinity_kcal_mol"]))
        single.SetProp("rmsd_lb_vs_best_pose_angstrom", str(score_row["rmsd_lb_vs_best_pose_angstrom"]))
        single.SetProp("rmsd_ub_vs_best_pose_angstrom", str(score_row["rmsd_ub_vs_best_pose_angstrom"]))
        writer.write(single)
        pose_mols.append(single)

        # Check symmetric 1-to-1 heavy-atom coordinate fidelity against raw PDBQT MODEL heavy coords
        single_heavy = Chem.RemoveHs(Chem.Mol(single))
        sdf_xyz = np.asarray(single_heavy.GetConformer(0).GetPositions(), dtype=float)
        raw_xyz = pdbqt_heavy_models[idx]
        if sdf_xyz.shape != raw_xyz.shape:
            raise ValueError(f"Heavy atom count mismatch in pose {idx + 1}: {sdf_xyz.shape} vs {raw_xyz.shape}")
        diffs = np.linalg.norm(sdf_xyz[:, None, :] - raw_xyz[None, :, :], axis=2)
        pose_drift = max(float(diffs.min(axis=1).max()), float(diffs.min(axis=0).max()))
        max_heavy_coord_drift = max(max_heavy_coord_drift, pose_drift)
    writer.close()

    sdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sdf_path.open("x", encoding="utf-8") as handle:
        handle.write(sdf_buffer.getvalue())

    if max_heavy_coord_drift > 0.002:
        raise AssertionError(f"Docked pose SDF heavy-atom drift > 0.002 A vs PDBQT: {max_heavy_coord_drift}")

    reloaded = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    if len(reloaded) != len(parsed_scores):
        raise ValueError(f"Reloaded SDF pose count {len(reloaded)} != expected {len(parsed_scores)}")
    for idx, (rmol, score_row) in enumerate(zip(reloaded, parsed_scores), start=1):
        if int(rmol.GetProp("mode")) != idx:
            raise ValueError(f"SDF mode ordering mismatch at pose {idx}")
        if abs(float(rmol.GetProp("affinity_kcal_mol")) - score_row["affinity_kcal_mol"]) > 1e-6:
            raise ValueError(f"SDF score mismatch at pose {idx}")

    return reloaded, round(max_heavy_coord_drift, 6)


def _git_provenance(root: Path) -> dict[str, Any]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--short"], cwd=root, capture_output=True, text=True)
    return {
        "git_head": commit.stdout.strip() if commit.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def run_vina_job(
    cfg: DockingConfig,
    job_dir: Path,
    *,
    repo_root: Path,
    job_name: str,
) -> dict[str, Any]:
    """Execute one traceable AutoDock Vina 1.2.7 job with immutable config, logs, SDF export, and provenance."""
    if job_dir.exists():
        raise FileExistsError(f"Docking job directory already exists; refusing overwrite: {job_dir}")

    validate_docking_config(cfg)
    job_dir.mkdir(parents=True, exist_ok=False)
    config_path = job_dir / "config.txt"
    stdout_path = job_dir / "stdout.log"
    stderr_path = job_dir / "stderr.log"
    sdf_path = job_dir / "poses.sdf"
    meta_path = job_dir / "metadata.json"

    config_text = render_vina_config(cfg, cwd=repo_root)
    with config_path.open("x", encoding="utf-8") as handle:
        handle.write(config_text)

    ver_proc = subprocess.run([str(cfg.executable), "--version"], cwd=repo_root, capture_output=True, text=True)
    vina_version = ver_proc.stdout.strip() or ver_proc.stderr.strip()

    cmd = [str(cfg.executable), "--config", _config_path_arg(config_path, repo_root)]
    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    elapsed_s = round(time.monotonic() - started, 3)

    with stdout_path.open("x", encoding="utf-8") as handle:
        handle.write(proc.stdout)
    with stderr_path.open("x", encoding="utf-8") as handle:
        handle.write(proc.stderr)

    status = "completed" if proc.returncode == 0 and cfg.out.is_file() else "failed"
    parsed_scores: list[dict[str, Any]] = []
    max_sdf_drift: float | None = None
    pose_mols: list[Chem.Mol] = []
    error_message: str | None = None

    if status == "completed":
        try:
            parsed_scores = parse_vina_pdbqt_scores(cfg.out.read_text(encoding="utf-8"))
            pose_mols, max_sdf_drift = export_poses_to_sdf(
                cfg.out, sdf_path, parsed_scores, job_name=job_name, seed=cfg.seed
            )
        except Exception as exc:  # noqa: BLE001 - record failure cleanly before raising
            status = "failed"
            error_message = str(exc)
    else:
        error_message = f"Vina exited with code {proc.returncode}"

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            return str(p.resolve())

    metadata = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "job_name": job_name,
        "status": status,
        "error": error_message,
        "command": [_config_path_arg(cfg.executable, repo_root), "--config", _config_path_arg(config_path, repo_root)],
        "cwd": str(repo_root),
        "elapsed_seconds": elapsed_s,
        "returncode": proc.returncode,
        "vina_version": vina_version,
        "vina_executable_sha256": sha256_file(cfg.executable),
        "meeko_version": meeko.__version__ if HAS_MEEKO else "0.8.0",
        "os_platform": platform.platform(),
        "architecture": platform.machine(),
        **_git_provenance(repo_root),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "inputs_sha256": {
            "receptor": sha256_file(cfg.receptor),
            "ligand": sha256_file(cfg.ligand),
            "config": sha256_file(config_path),
            **({"maps_fld": sha256_file(_maps_fld_path(cfg.maps))} if cfg.maps is not None else {}),
        },
        "outputs": {
            "pdbqt": _rel(cfg.out) if cfg.out.is_file() else None,
            "pdbqt_sha256": sha256_file(cfg.out) if cfg.out.is_file() else None,
            "sdf": _rel(sdf_path) if sdf_path.is_file() else None,
            "sdf_sha256": sha256_file(sdf_path) if sdf_path.is_file() else None,
            "stdout_log": _rel(stdout_path),
            "stderr_log": _rel(stderr_path),
            "pose_count": len(parsed_scores),
            "max_sdf_heavy_coord_drift_vs_pdbqt_angstrom": max_sdf_drift,
        },
        "scores": parsed_scores,
    }
    with meta_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")

    if status != "completed":
        raise RuntimeError(f"Vina job {job_name} failed: {error_message}")

    return {"metadata": metadata, "pose_mols": pose_mols, "scores": parsed_scores}
