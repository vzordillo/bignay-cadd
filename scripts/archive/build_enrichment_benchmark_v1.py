"""Curate and prepare M04b retrospective CysLT1R (PubChem Q9Y271 / 6RZ4) active/inactive/decoy benchmark."""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.docking import sha256_file
from bignay_cadd.ligand import prepare_ligand_state

try:
    from rdkit.Chem import rdFingerprintGenerator

    _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except (ImportError, AttributeError):
    _MORGAN_GEN = None


Q9Y271_AIDS_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/target/accession/Q9Y271/aids/JSON"
SEED_CLINICAL_CIDS = ("5717", "5281040")  # Zafirlukast, Montelukast
DECOY_SUBSTRUCTURE_QUERIES: tuple[str, ...] = (
    "O=C(O)CCC1=CC=CC=C1",
    "O=C(O)COc1ccccc1",
    "O=C(O)c1ccc(OCCCOc2ccccc2)cc1",
    "O=C(O)COc1ccc(Oc2ccccc2)cc1",
    "O=C(O)CCc1ccc(Oc2ccccc2)cc1",
    "O=C(O)COc1ccc(-c2ccccc2)cc1",
    "O=C(O)CCc1ccc(O)cc1",
    "O=C(O)c1ccc(NC=O)cc1",
    "O=C(O)c1ccc(OC)cc1",
    "O=C(O)CCCCc1ccccc1",
)

RAW_DIR = ROOT / "inputs" / "raw" / "pubchem" / "enrichment"
AIDS_CONCISE_RAW = RAW_DIR / "q9y271-aids-concise.json"
Q9Y_PROPS_RAW = RAW_DIR / "q9y271-properties.json"
DECOY_POOL_RAW = RAW_DIR / "pubchem-monoacid-decoy-pool.json"
MANIFEST_JSON = ROOT / "records" / "pubchem-benchmark-manifest.json"
LIBRARY_CSV = ROOT / "records" / "curation" / "compound_library.csv"

PREP_DIR = ROOT / "inputs" / "prepared" / "ligands" / "enrichment-6rz4-001"
OUT_LIB_CSV = ROOT / "records" / "enrichment_benchmark_library.csv"
OUT_PREP_JSON = ROOT / "records" / "enrichment_benchmark_prep.json"

ALLOWED_ELEMENTS = {6, 7, 8, 9, 15, 16, 17, 35, 53}


def _get_with_retry(url: str, *, retries: int = 4, timeout: int = 45) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(min(10.0, 1.5 * attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def _morgan_fp(mol: Chem.Mol) -> Any:
    if _MORGAN_GEN is not None:
        return _MORGAN_GEN.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def _largest_organic_mol(raw_smiles: str) -> Chem.Mol | None:
    parts = [p.strip() for p in raw_smiles.split(".") if p.strip()]
    best_mol: Chem.Mol | None = None
    best_ha = -1
    for p in parts:
        m = Chem.MolFromSmiles(p)
        if m is None:
            continue
        if any(a.GetAtomicNum() == 6 for a in m.GetAtoms()) and m.GetNumHeavyAtoms() > best_ha:
            best_mol = m
            best_ha = m.GetNumHeavyAtoms()
    if best_mol is None:
        return None
    if any(a.GetAtomicNum() not in ALLOWED_ELEMENTS for a in best_mol.GetAtoms()):
        return None
    return best_mol


def _neutralize_and_ionize_ph7_4(mol: Chem.Mol) -> tuple[str, int, str] | None:
    """Transform neutral/desalted molecule into major pH 7.4 microstate and verify MMFF94."""
    rw = Chem.RWMol(Chem.Mol(mol))
    for a in rw.GetAtoms():
        fc = a.GetFormalCharge()
        if fc == -1 and a.GetAtomicNum() in {7, 8}:
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
    except Exception:
        return None

    rw = Chem.RWMol(out)
    deprot = 0
    prot = 0
    for pat, idx_pos in (
        (Chem.MolFromSmarts("c1[nX3H1]nnn1"), 1),
        (Chem.MolFromSmarts("c1n[nX3H1]nn1"), 2),
        (Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[OX2H1]"), 3),
        (Chem.MolFromSmarts("[CX3](=[OX1])[NX3H1][SX4](=[OX1])(=[OX1])"), 2),
        (Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]"), 2),
    ):
        for m in rw.GetSubstructMatches(pat):
            at = rw.GetAtomWithIdx(m[idx_pos])
            if at.GetFormalCharge() == 0:
                at.SetFormalCharge(-1)
                at.SetNumExplicitHs(0)
                at.SetNoImplicit(True)
                deprot += 1

    aliph_amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$([N][C,S]=[O,S,N]);!$([N]c)]")
    for m in rw.GetSubstructMatches(aliph_amine):
        at = rw.GetAtomWithIdx(m[0])
        if at.GetFormalCharge() == 0 and all(nb.GetAtomicNum() in {1, 6} for nb in at.GetNeighbors()):
            hs = at.GetTotalNumHs()
            at.SetFormalCharge(1)
            at.SetNumExplicitHs(hs + 1)
            at.SetNoImplicit(True)
            prot += 1

    try:
        ion_mol = rw.GetMol()
        Chem.SanitizeMol(ion_mol)
        if not AllChem.MMFFHasAllMoleculeParams(Chem.AddHs(ion_mol)):
            return None
        fc_net = int(Chem.GetFormalCharge(ion_mol))
        return Chem.MolToSmiles(ion_mol, isomericSmiles=True), fc_net, f"pH7.4 deprot={deprot},prot={prot}"
    except Exception:
        return None


def _physchem(mol: Chem.Mol) -> dict[str, Any]:
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "clogp": float(Crippen.MolLogP(mol)),
        "tpsa": float(Descriptors.TPSA(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "rot_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
    }


def _fetch_pubchem_props(cids: list[str], batch_size: int = 120) -> dict[str, dict[str, Any]]:
    props: dict[str, dict[str, Any]] = {}
    for i in range(0, len(cids), batch_size):
        chunk = ",".join(cids[i : i + batch_size])
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{chunk}/property/"
            "SMILES,ConnectivitySMILES,MolecularWeight,XLogP,RotatableBondCount,Title/JSON"
        )
        r = _get_with_retry(url)
        for p in r.json().get("PropertyTable", {}).get("Properties", []):
            props[str(p["CID"])] = p
    return props


def main() -> None:
    if OUT_LIB_CSV.exists() or OUT_PREP_JSON.exists():
        raise FileExistsError("Enrichment benchmark records already exist; refusing overwrite.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fetch & cache strict single-protein Q9Y271 (human CysLT1R) concise assay tables
    if not AIDS_CONCISE_RAW.exists():
        aid_list = _get_with_retry(Q9Y271_AIDS_URL).json()["IdentifierList"]["AID"]
        all_rows: list[dict[str, Any]] = []
        for i in range(0, len(aid_list), 15):
            chunk = ",".join(str(a) for a in aid_list[i : i + 15])
            r = _get_with_retry(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{chunk}/concise/JSON")
            tbl = r.json().get("Table", {})
            cols = tbl.get("Columns", {}).get("Column", [])
            for row in tbl.get("Row", []):
                all_rows.append(dict(zip(cols, row["Cell"])))
        AIDS_CONCISE_RAW.write_text(
            json.dumps({"target_accession": "Q9Y271", "aids": aid_list, "rows": all_rows}, indent=2),
            encoding="utf-8",
        )
    aids_payload = json.loads(AIDS_CONCISE_RAW.read_text(encoding="utf-8"))
    raw_rows = aids_payload["rows"]

    aid_targets: dict[str, set[str]] = {}
    for d in raw_rows:
        aid = str(d.get("AID", ""))
        acc = str(d.get("Target Accession", "")).strip()
        if aid and acc:
            aid_targets.setdefault(aid, set()).add(acc)
    strict_q9y_aids = {aid for aid, accs in aid_targets.items() if accs == {"Q9Y271"}}

    by_cid_records: dict[str, list[dict[str, Any]]] = {}
    for d in raw_rows:
        if str(d.get("AID", "")) not in strict_q9y_aids:
            continue
        cid = str(d.get("CID", "")).strip()
        if cid:
            by_cid_records.setdefault(cid, []).append(d)

    all_q9y_cids = sorted(by_cid_records.keys())
    if not Q9Y_PROPS_RAW.exists():
        q9y_props = _fetch_pubchem_props(all_q9y_cids, batch_size=120)
        Q9Y_PROPS_RAW.write_text(json.dumps(q9y_props, indent=2), encoding="utf-8")
    q9y_props = json.loads(Q9Y_PROPS_RAW.read_text(encoding="utf-8"))

    # 2. Fetch & cache carboxylic-acid decoy pool via PubChem fastsubstructure
    if not DECOY_POOL_RAW.exists():
        dec_cids: list[str] = []
        seen_cids: set[str] = set()
        query_counts: dict[str, int] = {}
        for q in DECOY_SUBSTRUCTURE_QUERIES:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastsubstructure/smiles/{quote(q, safe='')}/cids/JSON?MaxRecords=500"
            r = _get_with_retry(url)
            got = [str(c) for c in r.json().get("IdentifierList", {}).get("CID", [])]
            query_counts[q] = len(got)
            for c in got:
                if c not in seen_cids:
                    seen_cids.add(c)
                    dec_cids.append(c)
        dec_props = _fetch_pubchem_props(dec_cids, batch_size=150)
        DECOY_POOL_RAW.write_text(
            json.dumps({"queries": list(DECOY_SUBSTRUCTURE_QUERIES), "query_counts": query_counts, "properties": dec_props}, indent=2),
            encoding="utf-8",
        )
    dec_pool_props = json.loads(DECOY_POOL_RAW.read_text(encoding="utf-8"))["properties"]

    if not MANIFEST_JSON.exists():
        MANIFEST_JSON.write_text(
            json.dumps(
                {
                    "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
                    "target_accession": "Q9Y271",
                    "receptor_uniprot_match": "CLTR1_HUMAN (PDB: 6RZ4)",
                    "total_aids_queried": len(aids_payload["aids"]),
                    "strict_single_protein_q9y271_aids": sorted(strict_q9y_aids),
                    "files": {
                        "aids_concise": {"path": str(AIDS_CONCISE_RAW.relative_to(ROOT)), "sha256": sha256_file(AIDS_CONCISE_RAW)},
                        "q9y271_properties": {"path": str(Q9Y_PROPS_RAW.relative_to(ROOT)), "sha256": sha256_file(Q9Y_PROPS_RAW)},
                        "decoy_pool": {"path": str(DECOY_POOL_RAW.relative_to(ROOT)), "sha256": sha256_file(DECOY_POOL_RAW)},
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Identify PRA connectivity to keep crystal positive control separate
    with LIBRARY_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = {r["code"]: r for r in csv.DictReader(handle)}
    pra_conn = lib_rows["PRA"]["inchikey"].split("-")[0]

    all_active_fps: list[Any] = [_morgan_fp(Chem.MolFromSmiles(lib_rows["PRA"]["smiles"]))]
    all_active_conns: set[str] = {pra_conn}
    inactive_conns: set[str] = set()

    best_by_scaf: dict[str, dict[str, Any]] = {}
    inactives_by_conn: dict[str, dict[str, Any]] = {}

    for cid, recs in by_cid_records.items():
        if cid == "4887":
            continue
        p = q9y_props.get(cid)
        if not p:
            continue
        smi = p.get("SMILES") or p.get("ConnectivitySMILES")
        if not smi:
            continue
        mol = _largest_organic_mol(smi)
        if mol is None or Chem.GetFormalCharge(mol) != 0:
            continue
        conn = Chem.MolToInchiKey(mol).split("-")[0]
        if conn == pra_conn:
            continue

        ic50_ki_vals: list[float] = []
        has_act_out = False
        has_inact_out = False
        has_ec50_lt10 = False
        for d in recs:
            aname = str(d.get("Activity Name", "")).strip()
            out = str(d.get("Activity Outcome", "")).strip()
            val = d.get("Activity Value [uM]")
            if out == "Active":
                has_act_out = True
            elif out == "Inactive":
                has_inact_out = True
            if aname == "EC50" and val not in ("", None):
                try:
                    if float(val) < 10.0:
                        has_ec50_lt10 = True
                except ValueError:
                    pass
            if aname in {"IC50", "Ki"} and val not in ("", None):
                try:
                    ic50_ki_vals.append(float(val))
                except ValueError:
                    pass

        ion = _neutralize_and_ionize_ph7_4(mol)
        if ion is None:
            continue
        ion_smiles, ion_fc, ion_note = ion
        props = _physchem(mol)
        title = str(p.get("Title") or f"CID_{cid}")
        min_pot = min(ic50_ki_vals) if ic50_ki_vals else None

        if min_pot is not None and min_pot <= 1.0:
            all_active_conns.add(conn)
            fp = _morgan_fp(mol)
            all_active_fps.append(fp)
            if ion_fc != -1 or props["mw"] < 320.0 or props["mw"] > 650.0 or props["rot_bonds"] > 15:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            if not scaf:
                continue
            pic50 = round(6.0 - float(np.log10(max(min_pot, 1e-9))), 3)
            cand = {
                "compound_id": f"CID_{cid}",
                "cid_raw": cid,
                "pref_name": title,
                "role": "active_diverse",
                "label": 1,
                "pic50_value": pic50,
                "ic50_um": round(min_pot, 6),
                "connectivity": conn,
                "murcko_scaffold": scaf,
                "neutral_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "ph7_4_smiles": ion_smiles,
                "formal_charge": ion_fc,
                "ionization_note": ion_note,
                "max_morgan_to_actives": 1.0,
                "_fp": fp,
                **props,
            }
            prev = best_by_scaf.get(scaf)
            cand_prio = (1 if cid in SEED_CLINICAL_CIDS else 0, cand["pic50_value"])
            prev_prio = ((1 if prev["cid_raw"] in SEED_CLINICAL_CIDS else 0, prev["pic50_value"]) if prev else (-1, -1.0))
            if cand_prio > prev_prio:
                best_by_scaf[scaf] = cand
        elif (min_pot is not None and min_pot >= 10.0 and not has_act_out and not has_ec50_lt10) or (
            has_inact_out and not has_act_out and not has_ec50_lt10 and not (min_pot is not None and min_pot < 10.0)
        ):
            inactive_conns.add(conn)
            pic50_in = round(6.0 - float(np.log10(max(min_pot, 1e-9))), 3) if min_pot is not None else ""
            cand_in = {
                "compound_id": f"CID_{cid}",
                "pref_name": title,
                "role": "confirmed_inactive",
                "label": 0,
                "pic50_value": pic50_in,
                "ic50_um": round(min_pot, 6) if min_pot is not None else "",
                "connectivity": conn,
                "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                "neutral_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "ph7_4_smiles": ion_smiles,
                "formal_charge": ion_fc,
                "ionization_note": ion_note,
                "max_morgan_to_actives": round(
                    float(max(DataStructs.TanimotoSimilarity(_morgan_fp(mol), afp) for afp in all_active_fps)),
                    4,
                ),
                **props,
            }
            if conn not in inactives_by_conn:
                inactives_by_conn[conn] = cand_in

    # Greedy diversity selection among -1 scaffold actives (pairwise Tanimoto < 0.55), seeded by Zafirlukast & Montelukast
    pool_actives = list(best_by_scaf.values())
    by_cid_active = {a["cid_raw"]: a for a in pool_actives}
    actives: list[dict[str, Any]] = []
    selected_fps: list[Any] = []
    used_scafs: set[str] = set()

    for seed_cid in SEED_CLINICAL_CIDS:
        cand = by_cid_active.get(seed_cid)
        if cand is None:
            raise ValueError(f"Expected seeded clinical CysLT1R antagonist CID {seed_cid} in strict Q9Y271 actives.")
        actives.append(cand)
        selected_fps.append(cand["_fp"])
        used_scafs.add(cand["murcko_scaffold"])

    remaining = sorted(
        [a for a in pool_actives if a["murcko_scaffold"] not in used_scafs],
        key=lambda r: (-r["pic50_value"], r["compound_id"]),
    )
    for cand in remaining:
        if len(actives) >= 25:
            break
        max_pair = max(DataStructs.TanimotoSimilarity(cand["_fp"], sfp) for sfp in selected_fps)
        if max_pair < 0.55:
            actives.append(cand)
            selected_fps.append(cand["_fp"])
            used_scafs.add(cand["murcko_scaffold"])

    for a in actives:
        a.pop("_fp", None)
        a.pop("cid_raw", None)

    inactives = sorted(inactives_by_conn.values(), key=lambda r: r["compound_id"])

    # Filter monoacid (-1) decoy candidates cleanly (Morgan < 0.35 to ALL 200 strict Q9Y271 actives + PRA)
    decoy_candidates: list[dict[str, Any]] = []
    seen_dec_conn: set[str] = set()
    for cid, p in dec_pool_props.items():
        smi = p.get("SMILES") or p.get("ConnectivitySMILES")
        if not smi or "." in smi:
            continue
        mw_pre = float(p.get("MolecularWeight") or 0.0)
        rot_pre = int(p.get("RotatableBondCount") or 0)
        if not (310.0 <= mw_pre <= 660.0 and 4 <= rot_pre <= 16):
            continue
        mol = _largest_organic_mol(smi)
        if mol is None or Chem.GetFormalCharge(mol) != 0:
            continue
        conn = Chem.MolToInchiKey(mol).split("-")[0]
        if conn in all_active_conns or conn in inactive_conns or conn in seen_dec_conn:
            continue
        ion = _neutralize_and_ionize_ph7_4(mol)
        if ion is None:
            continue
        ion_smiles, ion_fc, ion_note = ion
        if ion_fc != -1:
            continue
        fp = _morgan_fp(mol)
        max_sim = float(max(DataStructs.TanimotoSimilarity(fp, afp) for afp in all_active_fps))
        if max_sim >= 0.35:
            continue
        seen_dec_conn.add(conn)
        props = _physchem(mol)
        decoy_candidates.append(
            {
                "compound_id": f"CID_{cid}",
                "pref_name": str(p.get("Title") or f"CID_{cid}"),
                "role": "matched_decoy",
                "label": 0,
                "pic50_value": "",
                "ic50_um": "",
                "connectivity": conn,
                "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                "neutral_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "ph7_4_smiles": ion_smiles,
                "formal_charge": ion_fc,
                "ionization_note": ion_note,
                "max_morgan_to_actives": round(max_sim, 4),
                **props,
            }
        )

    ratio = 5
    target_decoys = len(actives) * ratio
    print(
        f"[M04b prep Q9Y271] Diverse -1 actives={len(actives)} (from {len(pool_actives)} scaffolds), "
        f"Inactives={len(inactives)}, Valid -1 decoy pool={len(decoy_candidates)} (need {target_decoys})",
        flush=True,
    )
    if len(decoy_candidates) < target_decoys:
        raise RuntimeError(f"Insufficient decoy candidates: {len(decoy_candidates)} < {target_decoys}")

    used_decoys: set[str] = set()
    matched_decoys: list[dict[str, Any]] = []
    for _ in range(ratio):
        for act in actives:
            best_d: dict[str, Any] | None = None
            best_dist = float("inf")
            for dec in decoy_candidates:
                if dec["compound_id"] in used_decoys or dec["formal_charge"] != act["formal_charge"]:
                    continue
                d = (
                    ((dec["mw"] - act["mw"]) / 50.0) ** 2
                    + ((dec["clogp"] - act["clogp"]) / 1.0) ** 2
                    + ((dec["hbd"] - act["hbd"]) / 1.0) ** 2
                    + ((dec["hba"] - act["hba"]) / 2.0) ** 2
                    + ((dec["rot_bonds"] - act["rot_bonds"]) / 2.0) ** 2
                )
                if d < best_dist:
                    best_dist = d
                    best_d = dec
            if best_d is None:
                raise RuntimeError("Exhausted decoys during 5:1 greedy matching.")
            used_decoys.add(best_d["compound_id"])
            best_d["matched_active_id"] = act["compound_id"]
            best_d["match_distance"] = round(float(best_dist), 4)
            matched_decoys.append(best_d)

    all_entries = actives + inactives + matched_decoys
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    prep_summaries: list[dict[str, Any]] = []
    lib_out_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(all_entries, start=1):
        sid = f"{entry['role']}__{entry['compound_id']}"
        spec = {
            "state_id": sid,
            "parent_code": entry["compound_id"],
            "pubchem_cid": int(entry["compound_id"].replace("CID_", "")),
            "role": entry["role"],
            "target_ph": 7.4,
            "expected_formal_charge": entry["formal_charge"],
            "smiles": entry["ph7_4_smiles"],
        }
        res = prepare_ligand_state(
            spec,
            PREP_DIR,
            num_confs=10,
            seed=20261204,
            max_iters=1000,
            allow_unspecified_stereo=True,
            rigid_macrocycles=True,
        )
        prep_summaries.append(res)
        lib_out_rows.append(
            {
                "state_id": sid,
                "compound_id": entry["compound_id"],
                "pref_name": entry["pref_name"],
                "role": entry["role"],
                "label": entry["label"],
                "pic50_value": entry["pic50_value"],
                "ic50_um": entry["ic50_um"],
                "formal_charge": entry["formal_charge"],
                "mw": round(entry["mw"], 3),
                "clogp": round(entry["clogp"], 3),
                "tpsa": round(entry["tpsa"], 3),
                "hbd": entry["hbd"],
                "hba": entry["hba"],
                "rot_bonds": entry["rot_bonds"],
                "heavy_atoms": entry["heavy_atoms"],
                "max_morgan_to_actives": entry["max_morgan_to_actives"],
                "matched_active_id": entry.get("matched_active_id", ""),
                "match_distance": entry.get("match_distance", ""),
                "murcko_scaffold": entry["murcko_scaffold"],
                "connectivity": entry["connectivity"],
                "neutral_smiles": entry["neutral_smiles"],
                "ph7_4_smiles": entry["ph7_4_smiles"],
                "force_field": res["conformer_generation"]["force_field"],
                "fallback_used": res["conformer_generation"]["fallback_used"],
                "sdf": str(Path(res["artifacts"]["sdf"]).resolve().relative_to(ROOT.resolve())),
                "pdbqt": str(Path(res["artifacts"]["pdbqt"]).resolve().relative_to(ROOT.resolve())),
                "sdf_sha256": res["artifacts"]["sdf_sha256"],
                "pdbqt_sha256": res["artifacts"]["pdbqt_sha256"],
            }
        )
        if idx % 40 == 0 or idx == len(all_entries):
            print(f"[M04b prep Q9Y271] Prepared {idx}/{len(all_entries)} ligands", flush=True)

    with OUT_LIB_CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lib_out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(lib_out_rows)

    def _stats_group(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(items),
            "mw_median": round(float(np.median([x["mw"] for x in items])), 2),
            "clogp_median": round(float(np.median([x["clogp"] for x in items])), 2),
            "hbd_median": round(float(np.median([x["hbd"] for x in items])), 2),
            "hba_median": round(float(np.median([x["hba"] for x in items])), 2),
            "rot_bonds_median": round(float(np.median([x["rot_bonds"] for x in items])), 2),
            "formal_charge_set": sorted({x["formal_charge"] for x in items}),
            "max_morgan_to_actives_max": round(float(max(x["max_morgan_to_actives"] for x in items)), 4),
        }

    prep_payload = {
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "M04b_prep",
        "target_accession": "Q9Y271",
        "receptor_uniprot_match": "CLTR1_HUMAN (PDB: 6RZ4)",
        "source": "PubChem BioAssay strict single-protein Q9Y271 (CysLT1R) + fastsubstructure monoacid decoys",
        "pubchem_manifest": str(MANIFEST_JSON.relative_to(ROOT)),
        "cohort_property_matching": {
            "active_diverse": _stats_group(actives),
            "matched_decoy": _stats_group(matched_decoys),
            "confirmed_inactive": _stats_group(inactives),
        },
        "zafirlukast_cid_5717_in_actives": any(x["compound_id"] == "CID_5717" for x in actives),
        "montelukast_cid_5281040_in_actives": any(x["compound_id"] == "CID_5281040" for x in actives),
        "fallback_uff_count": sum(1 for r in prep_summaries if r["conformer_generation"]["fallback_used"]),
        "max_roundtrip_drift_angstrom": round(max(r["roundtrip_verification"]["max_heavy_atom_drift_angstrom"] for r in prep_summaries), 6),
        "library_csv": str(OUT_LIB_CSV.relative_to(ROOT)),
        "library_csv_sha256": sha256_file(OUT_LIB_CSV),
    }
    with OUT_PREP_JSON.open("x", encoding="utf-8") as handle:
        json.dump(prep_payload, handle, indent=2)

    print(
        f"[M04b prep Q9Y271] Done: {len(lib_out_rows)} ligands | UFF fallbacks={prep_payload['fallback_uff_count']} | "
        f"Active MW={prep_payload['cohort_property_matching']['active_diverse']['mw_median']} vs "
        f"Decoy MW={prep_payload['cohort_property_matching']['matched_decoy']['mw_median']} | "
        f"Zafirlukast={prep_payload['zafirlukast_cid_5717_in_actives']}, Montelukast={prep_payload['montelukast_cid_5281040_in_actives']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
