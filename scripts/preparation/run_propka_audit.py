"""Run PROPKA 3.5.1 across apo, water+Na+, and holo (KNT) receptor states."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import gemmi
import numpy as np
import propka

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import parse_pdb_atoms, parse_sdf_heavy_atoms


def sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_hetatm(serial: int, atom_name: str, resname: str, chain: str, resseq: int, xyz, elem: str) -> str:
    """Format a fixed-width PDB `HETATM` record for PROPKA input preparation.

    Args:
        serial: Input `serial` value.
        atom_name: Input `atom_name` value.
        resname: Input `resname` value.
        chain: Input `chain` value.
        resseq: Input `resseq` value.
        xyz: Input `xyz` value.
        elem: Input `elem` value.

    Returns:
        Computed result.
    """
    aname = f" {atom_name:<3s}" if len(atom_name) < 4 else f"{atom_name:<4s}"
    return (
        f"HETATM{serial:5d} {aname} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}\n"
    )


def extract_raw_heteroatoms(raw_cif: Path):
    """Extract ligand, ion, and water heteroatom lines from `6RZ4.cif`.

    Args:
        raw_cif: Input `raw_cif` value.
    """
    struct = gemmi.read_structure(str(raw_cif))
    waters_na = []
    knt = []
    for chain in struct[0]:
        for residue in chain:
            if residue.name == "HOH" and residue.seqid.num in {2106, 2111}:
                for atom in residue:
                    if not atom.element.is_hydrogen:
                        waters_na.append(("W", residue.seqid.num, "HOH", atom.name, [atom.pos.x, atom.pos.y, atom.pos.z], atom.element.name))
            elif residue.name == "NA" and residue.seqid.num == 2002:
                for atom in residue:
                    waters_na.append(("C", 2002, "NA", atom.name, [atom.pos.x, atom.pos.y, atom.pos.z], atom.element.name))
            elif residue.name == "KNT":
                for atom in residue:
                    if not atom.element.is_hydrogen:
                        knt.append(("L", 2001, "KNT", atom.name, [atom.pos.x, atom.pos.y, atom.pos.z], atom.element.name))
    return waters_na, knt


def run_propka(pdb_path: Path, output_dir: Path) -> Path:
    """Execute `propka3` on a receptor PDB model and return the generated `.pka` path.

    Args:
        pdb_path: Input `pdb_path` value.
        output_dir: Input `output_dir` value.

    Returns:
        Computed result.
    """
    propka_bin = str(Path(sys.executable).with_name("propka3"))
    cmd = [propka_bin, pdb_path.name]
    log_path = output_dir / f"{pdb_path.stem}.propka.log"
    proc = subprocess.run(cmd, cwd=output_dir, capture_output=True, text=True)
    log_path.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"propka3 failed on {pdb_path.name} (rc={proc.returncode}): {proc.stderr}")
    pka_path = output_dir / f"{pdb_path.stem}.pka"
    if not pka_path.is_file():
        raise FileNotFoundError(f"Expected PROPKA output missing: {pka_path}")
    return pka_path


def parse_pka_file(pka_path: Path):
    """Parse residue pKa predictions from a PROPKA `.pka` output file.

    Args:
        pka_path: Input `pka_path` value.
    """
    text = pka_path.read_text(encoding="utf-8")
    summary_match = re.search(
        r"SUMMARY OF THIS PREDICTION\s*\n\s*Group\s+pKa\s+model-pKa.*?\n(.*?)(?:\n-{5,}|\Z)",
        text,
        re.S,
    )
    if not summary_match:
        raise ValueError(f"Could not find SUMMARY OF THIS PREDICTION in {pka_path}")

    # Parse buried % from detailed table (first section of .pka)
    buried_map = {}
    detail_match = re.search(
        r"Group\s+pKa\s+model-pKa\s+ligand\s+atom-type\s+%\s*Buried.*?\n(.*?)(?:\n-{5,}|\Z)",
        text,
        re.S,
    )
    if not detail_match:
        detail_match = re.search(r"SUMMARY OF THIS PREDICTION", text)
        detail_text = text[: detail_match.start()] if detail_match else text
    else:
        detail_text = detail_match.group(1)

    for line in detail_text.splitlines():
        m = re.match(r"^\s*([A-Z0-9+-]{2,4})\s+(-?\d+\w?)\s+([A-Za-z0-9])\s+(-?[\d.]+)\s+([\d.]+)\s+\S+\s+\S+\s+([\d.]+)\s*%", line)
        if m:
            buried_map[(m.group(1).strip(), m.group(2).strip(), m.group(3).strip())] = float(m.group(6))

    rows = []
    for line in summary_match.group(1).splitlines():
        m = re.match(r"^\s*([A-Z0-9+-]{2,4})\s+(-?\d+\w?)\s+([A-Za-z0-9])\s+(-?[\d.]+)\s+([\d.]+)(.*)$", line)
        if not m:
            continue
        group, resseq, chain, pka_val, model_pka, rest = m.groups()
        rows.append(
            {
                "group": group.strip(),
                "resseq": resseq.strip(),
                "chain": chain.strip(),
                "pka": float(pka_val),
                "model_pka": float(model_pka),
                "buried_percent": buried_map.get((group.strip(), resseq.strip(), chain.strip())),
                "note": rest.strip(),
            }
        )
    return rows


def non_standard_at_ph74(group: str, pka: float) -> bool:
    """Identify titratable residues whose predicted pKa shifts protonation at pH 7.4.

    Args:
        group: Input `group` value.
        pka: Input `pka` value.

    Returns:
        Computed result.
    """
    if group in {"ASP", "GLU"}:
        return pka > 7.4
    if group in {"HIS"}:
        return pka > 7.4
    if group in {"LYS", "ARG", "CYS", "TYR"}:
        return pka < 7.4
    return False


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor-pdb", type=Path, required=True)
    parser.add_argument("--raw-cif", type=Path, required=True)
    parser.add_argument("--reference-sdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)

    prot_lines = [l for l in args.receptor_pdb.read_text(encoding="utf-8").splitlines(keepends=True) if l.startswith(("ATOM  ", "TER"))]
    prot_text = "".join(prot_lines)
    waters_na, knt = extract_raw_heteroatoms(args.raw_cif)

    apo_pdb = out / "apo.pdb"
    apo_pdb.write_text(prot_text + ("END\n" if not prot_text.endswith("END\n") else ""), encoding="utf-8")

    serial = 3000
    wn_lines = []
    for ch, rseq, rname, aname, xyz, elem in waters_na:
        serial += 1
        wn_lines.append(format_hetatm(serial, aname, rname, ch, rseq, xyz, elem))
    waters_na_pdb = out / "waters_na.pdb"
    waters_na_pdb.write_text(prot_text + "TER\n" + "".join(wn_lines) + "END\n", encoding="utf-8")

    knt_lines = []
    for ch, rseq, rname, aname, xyz, elem in knt:
        serial += 1
        knt_lines.append(format_hetatm(serial, aname, rname, ch, rseq, xyz, elem))
    holo_pdb = out / "holo.pdb"
    holo_pdb.write_text(prot_text + "TER\n" + "".join(wn_lines) + "TER\n" + "".join(knt_lines) + "END\n", encoding="utf-8")

    predictions = {}
    for label, pdb_path in [("apo", apo_pdb), ("waters_na", waters_na_pdb), ("holo", holo_pdb)]:
        pka_path = run_propka(pdb_path, out)
        predictions[label] = parse_pka_file(pka_path)

    # Compute residue distances to crystal KNT
    prot_atoms = parse_pdb_atoms(args.receptor_pdb, include_hydrogens=False)
    knt_atoms = parse_sdf_heavy_atoms(args.reference_sdf)
    knt_xyz = np.array([a["xyz"] for a in knt_atoms], dtype=float)
    res_xyz = {}
    for atom in prot_atoms:
        res_xyz.setdefault((atom["chain"], atom["res_id"]), []).append(atom["xyz"])
    res_knt_dist = {}
    for rk, pts in res_xyz.items():
        d = np.linalg.norm(np.array(pts)[:, None, :] - knt_xyz[None, :, :], axis=2)
        res_knt_dist[rk] = round(float(d.min()), 3)

    # Combine protein ionizable residues across all 3 runs
    by_key = {}
    for label in ("apo", "waters_na", "holo"):
        for row in predictions[label]:
            if row["group"] in {"KNT", "N+", "C-"} or row["chain"] in {"W", "C", "L"}:
                key = (row["group"], row["chain"], row["resseq"])
            else:
                key = (row["group"], row["chain"], row["resseq"])
            rec = by_key.setdefault(
                key,
                {
                    "group": row["group"],
                    "chain": row["chain"],
                    "resseq": row["resseq"],
                    "model_pka": row["model_pka"],
                    "nearest_knt_angstrom": res_knt_dist.get((row["chain"], row["resseq"])),
                },
            )
            rec[f"pka_{label}"] = row["pka"]
            if row["buried_percent"] is not None:
                rec[f"buried_{label}"] = row["buried_percent"]

    sodium_site = {("A", "69"), ("B", "291")}
    flagged = []
    for key, rec in by_key.items():
        grp, ch, rseq = key
        pkas = [rec.get(k) for k in ("pka_apo", "pka_waters_na", "pka_holo") if rec.get(k) is not None]
        d_knt = rec["nearest_knt_angstrom"]
        is_pocket = d_knt is not None and d_knt <= 6.0
        is_na_site = (ch, rseq) in sodium_site
        is_borderline = any(5.9 <= p <= 8.9 for p in pkas)
        is_shifted_state = any(non_standard_at_ph74(grp, p) for p in pkas)
        is_ligand_or_term = grp in {"N+", "C-", "KNT"}
        reasons = []
        if is_pocket:
            reasons.append("pocket<=6A")
        if is_na_site:
            reasons.append("sodium_site")
        if is_borderline:
            reasons.append("near_pH7.4")
        if is_shifted_state:
            reasons.append("nonstandard_pH7.4_state")
        if is_ligand_or_term:
            reasons.append("terminus_or_ligand")
        if reasons:
            flagged.append({**rec, "reasons": reasons})

    flagged.sort(key=lambda r: (r["chain"], int(re.match(r"^-?\d+", r["resseq"]).group(0)), r["group"]))

    summary = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "propka_version": propka.__version__,
        "inputs": {
            "receptor_pdb": str(args.receptor_pdb),
            "receptor_pdb_sha256": sha256(args.receptor_pdb),
            "raw_cif": str(args.raw_cif),
            "raw_cif_sha256": sha256(args.raw_cif),
            "reference_sdf": str(args.reference_sdf),
            "reference_sdf_sha256": sha256(args.reference_sdf),
        },
        "predictions": predictions,
        "combined_table": list(by_key.values()),
        "flagged": flagged,
    }
    (out / "propka_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"PROPKA {propka.__version__} audit written to {out / 'propka_summary.json'}")
    print(f"{'Group':<5} {'Ch':<2} {'Res':>4} {'Model':>6} {'Apo':>7} {'W+Na':>7} {'Holo':>7} {'Bur%':>5} {'dKNT':>6}  Reasons")
    for r in flagged:
        bur = f"{r.get('buried_holo', r.get('buried_apo', 0.0)):4.0f}%" if r.get("buried_holo") is not None or r.get("buried_apo") is not None else "  —  "
        dk = f"{r['nearest_knt_angstrom']:6.2f}" if r["nearest_knt_angstrom"] is not None else "   —  "
        print(
            f"{r['group']:<5} {r['chain']:<2} {r['resseq']:>4} {r['model_pka']:6.2f} "
            f"{r.get('pka_apo', float('nan')):7.2f} {r.get('pka_waters_na', float('nan')):7.2f} "
            f"{r.get('pka_holo', float('nan')):7.2f} {bur:>5} {dk}  {','.join(r['reasons'])}"
        )


if __name__ == "__main__":
    main()
