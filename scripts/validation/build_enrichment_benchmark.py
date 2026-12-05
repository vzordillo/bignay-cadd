"""Curate and prepare strictly human CysLT1R (Q9Y271 / 6RZ4) enrichment benchmark."""

from __future__ import annotations

import csv
import json
import shutil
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


SEED_CLINICAL_CIDS = ("5717", "5281040")  # Zafirlukast, Montelukast

# Strictly curated allowlist of explicitly human CysLT1R binding/antagonism assays (PubChem Q9Y271)
HUMAN_CYSLT1R_ACTIVE_AIDS: dict[str, str] = {
    "55231": "Human lung membrane CysLT1R (LTD4 receptor) inhibition [IC50]",
    "55232": "Human lung membrane CysLT1R [3H]LTD4 binding affinity [Ki]",
    "102799": "Human DMSO-differentiated U937 membrane [3H]LTD4 binding [IC50]",
    "102800": "Human U937 cell membrane [3H]LTD4 binding [IC50]",
    "497575": "Human dU937 CysLT1R LTD4-induced Ca2+ antagonism [IC50]",
    "566263": "Human LTD4 receptor (CysLT1R) inhibition [IC50]",
    "751668": "Human recombinant CysLT1R in CHOK1 [3H]LTD4 displacement [IC50/Ki]",
    "1171359": "Human CysLT1R in CHO LTD4-induced antagonism [IC50]",
    "1194279": "Human CysLT1R in CHO LTD4-induced antagonism [IC50]",
    "1236046": "Human CysLT1R in CHOK1 LTD4-induced antagonism [IC50]",
    "1236112": "Human CysLT1R antagonist activity [IC50]",
    "1333945": "Human CysLT1R in AV12-664 antagonism [IC50]",
    "1410776": "Human CysLT1R in COS7 antagonist potency [Kd]",
    "1877343": "Human CysLT1R antagonist activity [IC50]",
    "1877351": "Human CysLT1R in CHO LTD4-induced antagonism [IC50]",
}

HUMAN_CYSLT1R_INACTIVE_ONLY_AIDS: dict[str, str] = {
    "625145": "DrugMatrix human recombinant CysLT1R [3H]LTD4 radioligand binding",
    "1789972": "Human LTD4/H Cerep selectivity binding panel",
    "1790042": "Human CYSLT1_HS Eurofins-Panlabs selectivity panel",
    "1790475": "Human CYSLT1_HS Eurofins-Panlabs selectivity panel",
    "1790546": "Human CYSLT1_HS Eurofins-Panlabs selectivity panel",
    "1791410": "Human LTD4 (h) CysLT1 CEREP ligand profiling",
    "1794488": "Human CysLT1 Eurofins-Panlabs radioligand binding at 10 uM",
    "2201787": "Human CYSLT1_HS Eurofins SafetyScreen44 radioactive assay",
    "2281933": "Human LTD4 receptor Cerep binding panel at 10 uM",
    "2282042": "Human CYSLT1_HS Eurofins SafetyScreen44 at 30 uM",
}

HUMAN_CYSLT1R_ALL_INACTIVE_AIDS = set(HUMAN_CYSLT1R_ACTIVE_AIDS) | set(HUMAN_CYSLT1R_INACTIVE_ONLY_AIDS)

EXPLICIT_REJECTED_AID_REASONS: dict[str, str] = {
    "55233": "non_human_species_guinea_pig_lung",
    "55234": "species_not_explicitly_human",
    "55235": "species_not_explicitly_human",
    "101441": "non_receptor_basophil_leukotriene_release_assay",
    "101442": "non_receptor_leukocyte_leukotriene_release_assay",
    "101444": "ambiguous_ltd4_inhibition_species_unspecified",
    "1255886": "agonist_activity_and_unknown_origin",
    "1301650": "receptor_species_unknown_origin",
    "1446800": "receptor_species_unknown_origin",
    "1794622": "mismatched_non_cyslt1r_subtype_assay",
    "1877361": "agonist_activity_not_antagonist",
}

NEUTRAL_EBC_DECOY_QUERIES: tuple[str, ...] = (
    "CCOC(=O)c1ccc(OC)cc1",
    "COc1ccc(OCc2ccccc2)cc1",
    "COc1ccc(OCC(=O)OC)cc1",
    "COC(=O)c1ccc(OC)c(OC)c1",
    "CCOC(=O)c1cc(OC)ccc1OC",
    "COc1ccc(C(=O)OCC)cc1",
)

RAW_DIR = ROOT / "inputs" / "raw" / "pubchem" / "enrichment_q9y271"
AIDS_CONCISE_RAW = RAW_DIR / "q9y271-aids-concise.json"
Q9Y_PROPS_RAW = RAW_DIR / "q9y271-properties.json"
DECOY_POOL_RAW = RAW_DIR / "pubchem-monoacid-decoy-pool.json"
NEUTRAL_DECOY_POOL_RAW = RAW_DIR / "pubchem-neutral-ebc-decoy-pool.json"
MANIFEST_V2_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_pubchem_manifest.json"
LIBRARY_CSV = ROOT / "records" / "curation" / "compound_library.csv"
V1_LIB_CSV = ROOT / "records" / "archive" / "enrichment_benchmark_library.csv"

PREP_V2_DIR = ROOT / "inputs" / "prepared" / "ligands" / "benchmark_q9y271"
OUT_LIB_V2_CSV = ROOT / "records" / "validation" / "enrichment_q9y271_library.csv"
OUT_PREP_V2_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_prep.json"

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


def _classify_rejected_reason(aid: str, assay_name: str) -> str:
    if aid in EXPLICIT_REJECTED_AID_REASONS:
        return EXPLICIT_REJECTED_AID_REASONS[aid]
    low = assay_name.lower()
    if "unknown origin" in low:
        return "receptor_species_unknown_origin"
    if "guinea pig" in low or "rat " in low or "mouse" in low:
        return "non_human_species"
    if "release" in low or "basophil" in low:
        return "non_receptor_release_assay"
    if "agonist" in low and "antagonist" not in low:
        return "agonist_activity_not_antagonist"
    return "single_point_or_unverified_format_not_in_curated_allowlist"


def main() -> None:
    """Execute the command-line workflow entry point."""
    if OUT_LIB_V2_CSV.exists() or OUT_PREP_V2_JSON.exists():
        raise FileExistsError("Q9Y271 enrichment benchmark outputs already exist; refusing overwrite.")

    aids_payload = json.loads(AIDS_CONCISE_RAW.read_text(encoding="utf-8"))
    raw_rows = aids_payload["rows"]
    q9y_props = json.loads(Q9Y_PROPS_RAW.read_text(encoding="utf-8"))
    dec_pool_props = json.loads(DECOY_POOL_RAW.read_text(encoding="utf-8"))["properties"]

    # Fetch neutral EBC-matched decoy pool once and cache
    if not NEUTRAL_DECOY_POOL_RAW.exists():
        neut_cids: list[str] = []
        seen: set[str] = set()
        q_counts: dict[str, int] = {}
        for q in NEUTRAL_EBC_DECOY_QUERIES:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastsubstructure/smiles/{quote(q, safe='')}/cids/JSON?MaxRecords=300"
            r = _get_with_retry(url)
            got = [str(c) for c in r.json().get("IdentifierList", {}).get("CID", [])]
            q_counts[q] = len(got)
            for c in got:
                if c not in seen:
                    seen.add(c)
                    neut_cids.append(c)
        neut_props = _fetch_pubchem_props(neut_cids, batch_size=150)
        NEUTRAL_DECOY_POOL_RAW.write_text(
            json.dumps({"queries": list(NEUTRAL_EBC_DECOY_QUERIES), "query_counts": q_counts, "properties": neut_props}, indent=2),
            encoding="utf-8",
        )
    neut_pool_props = json.loads(NEUTRAL_DECOY_POOL_RAW.read_text(encoding="utf-8"))["properties"]

    # Audit every single-protein Q9Y271 AID into accepted vs rejected with explicit reasons
    aid_targets: dict[str, set[str]] = {}
    aid_titles: dict[str, str] = {}
    for d in raw_rows:
        aid = str(d.get("AID", ""))
        acc = str(d.get("Target Accession", "")).strip()
        if aid and acc:
            aid_targets.setdefault(aid, set()).add(acc)
        if aid and aid not in aid_titles and d.get("Assay Name"):
            aid_titles[aid] = str(d.get("Assay Name"))
    strict_q9y_aids = {aid for aid, accs in aid_targets.items() if accs == {"Q9Y271"}}

    rejected_audit: dict[str, dict[str, str]] = {}
    for aid in sorted(strict_q9y_aids, key=int):
        if aid not in HUMAN_CYSLT1R_ALL_INACTIVE_AIDS:
            rejected_audit[aid] = {
                "reason": _classify_rejected_reason(aid, aid_titles.get(aid, "")),
                "assay_name": aid_titles.get(aid, "")[:140],
            }

    # Index rows strictly within curated human CysLT1R allowlists
    by_cid_records: dict[str, list[dict[str, Any]]] = {}
    for d in raw_rows:
        aid = str(d.get("AID", ""))
        if aid not in HUMAN_CYSLT1R_ALL_INACTIVE_AIDS:
            continue
        cid = str(d.get("CID", "")).strip()
        if cid:
            by_cid_records.setdefault(cid, []).append(d)

    with LIBRARY_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = {r["code"]: r for r in csv.DictReader(handle)}
    pra_conn = lib_rows["PRA"]["inchikey"].split("-")[0]
    ebc_mol = Chem.MolFromSmiles(lib_rows["EBC"]["smiles"])
    ebc_conn = lib_rows["EBC"]["inchikey"].split("-")[0]
    ebc_fp = _morgan_fp(ebc_mol)
    ebc_props = _physchem(ebc_mol)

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

        # Strictly separate active qualifying records (HUMAN_CYSLT1R_ACTIVE_AIDS) vs inactive records
        qual_active_hits: list[tuple[float, str, str, str]] = []
        qual_inactive_hits: list[tuple[float | None, str, str, str]] = []
        has_any_active_signal = False

        for d in recs:
            aid = str(d.get("AID", ""))
            aname = str(d.get("Activity Name", "")).strip()
            out = str(d.get("Activity Outcome", "")).strip()
            assay_nm = str(d.get("Assay Name", "")).strip()
            val_raw = d.get("Activity Value [uM]")
            val: float | None = None
            if val_raw not in ("", None):
                try:
                    val = float(val_raw)
                except ValueError:
                    val = None

            if out == "Active":
                has_any_active_signal = True
            if aname == "EC50" and val is not None and val < 10.0:
                has_any_active_signal = True
            if aname in {"IC50", "Ki", "Kd"} and val is not None and val < 10.0:
                has_any_active_signal = True

            if aid in HUMAN_CYSLT1R_ACTIVE_AIDS and aname in {"IC50", "Ki", "Kd"} and val is not None and val <= 1.0:
                qual_active_hits.append((val, aid, aname, assay_nm))
            elif aid in HUMAN_CYSLT1R_ALL_INACTIVE_AIDS and (
                out == "Inactive" or (aname in {"IC50", "Ki", "Kd"} and val is not None and val >= 10.0)
            ):
                qual_inactive_hits.append((val, aid, aname or out, assay_nm))

        ion = _neutralize_and_ionize_ph7_4(mol)
        if ion is None:
            continue
        ion_smiles, ion_fc, ion_note = ion
        props = _physchem(mol)
        title = str(p.get("Title") or f"CID_{cid}")

        if qual_active_hits:
            qual_active_hits.sort(key=lambda x: (x[0], int(x[1])))
            min_pot, q_aid, q_aname, q_assay = qual_active_hits[0]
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
                "qualifying_aid": q_aid,
                "qualifying_activity_name": q_aname,
                "qualifying_assay_name": q_assay[:160],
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
        elif qual_inactive_hits and not has_any_active_signal:
            qual_inactive_hits.sort(key=lambda x: (x[0] is None, -(x[0] or 0.0), int(x[1])))
            val_in, q_aid, q_aname, q_assay = qual_inactive_hits[0]
            inactive_conns.add(conn)
            pic50_in = round(6.0 - float(np.log10(max(val_in, 1e-9))), 3) if val_in is not None else ""
            cand_in = {
                "compound_id": f"CID_{cid}",
                "pref_name": title,
                "role": "confirmed_inactive",
                "label": 0,
                "pic50_value": pic50_in,
                "ic50_um": round(val_in, 6) if val_in is not None else "",
                "qualifying_aid": q_aid,
                "qualifying_activity_name": q_aname,
                "qualifying_assay_name": q_assay[:160],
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

    # Select 25 diverse -1 human CysLT1R antagonists (pairwise Tanimoto < 0.55)
    pool_actives = list(best_by_scaf.values())
    by_cid_active = {a["cid_raw"]: a for a in pool_actives}
    actives: list[dict[str, Any]] = []
    selected_fps: list[Any] = []
    used_scafs: set[str] = set()

    for seed_cid in SEED_CLINICAL_CIDS:
        cand = by_cid_active.get(seed_cid)
        if cand is None:
            raise ValueError(f"Expected clinical human CysLT1R antagonist CID {seed_cid} in strict human allowlist.")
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

    # Filter -1 matched decoys (5:1 = 125)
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
        if ion is None or ion[1] != -1:
            continue
        ion_smiles, ion_fc, ion_note = ion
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
                "qualifying_aid": "",
                "qualifying_activity_name": "",
                "qualifying_assay_name": "PubChem monoacid decoy pool (charge/property matched)",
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
                raise RuntimeError("Exhausted -1 decoys during 5:1 greedy matching.")
            used_decoys.add(best_d["compound_id"])
            best_d["matched_active_id"] = act["compound_id"]
            best_d["match_distance"] = round(float(best_dist), 4)
            matched_decoys.append(best_d)

    # Filter 25 neutral (0-charge) decoys property-matched to EBC (MW ~356, cLogP ~3.87, HBD 0, HBA 6, rot 7)
    neut_candidates: list[dict[str, Any]] = []
    seen_neut_conn: set[str] = set()
    for cid, p in neut_pool_props.items():
        smi = p.get("SMILES") or p.get("ConnectivitySMILES")
        if not smi or "." in smi:
            continue
        mw_pre = float(p.get("MolecularWeight") or 0.0)
        rot_pre = int(p.get("RotatableBondCount") or 0)
        if not (280.0 <= mw_pre <= 440.0 and 3 <= rot_pre <= 11):
            continue
        mol = _largest_organic_mol(smi)
        if mol is None or Chem.GetFormalCharge(mol) != 0:
            continue
        conn = Chem.MolToInchiKey(mol).split("-")[0]
        if conn in all_active_conns or conn in inactive_conns or conn in seen_dec_conn or conn == ebc_conn or conn in seen_neut_conn:
            continue
        ion = _neutralize_and_ionize_ph7_4(mol)
        if ion is None or ion[1] != 0:
            continue
        ion_smiles, ion_fc, ion_note = ion
        fp = _morgan_fp(mol)
        max_sim_act = float(max(DataStructs.TanimotoSimilarity(fp, afp) for afp in all_active_fps))
        sim_ebc = float(DataStructs.TanimotoSimilarity(fp, ebc_fp))
        if max_sim_act >= 0.35 or sim_ebc >= 0.35:
            continue
        seen_neut_conn.add(conn)
        props = _physchem(mol)
        dist_ebc = (
            ((props["mw"] - ebc_props["mw"]) / 35.0) ** 2
            + ((props["clogp"] - ebc_props["clogp"]) / 0.8) ** 2
            + ((props["hbd"] - ebc_props["hbd"]) / 1.0) ** 2
            + ((props["hba"] - ebc_props["hba"]) / 1.5) ** 2
            + ((props["rot_bonds"] - ebc_props["rot_bonds"]) / 2.0) ** 2
        )
        neut_candidates.append(
            {
                "compound_id": f"CID_{cid}",
                "pref_name": str(p.get("Title") or f"CID_{cid}"),
                "role": "neutral_ebc_matched_decoy",
                "label": 0,
                "pic50_value": "",
                "ic50_um": "",
                "qualifying_aid": "",
                "qualifying_activity_name": "",
                "qualifying_assay_name": "PubChem neutral decoy pool matched to EBC (charge=0)",
                "matched_active_id": "EBC_neutral",
                "match_distance": round(float(dist_ebc), 4),
                "connectivity": conn,
                "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                "neutral_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "ph7_4_smiles": ion_smiles,
                "formal_charge": ion_fc,
                "ionization_note": ion_note,
                "max_morgan_to_actives": round(max(max_sim_act, sim_ebc), 4),
                **props,
            }
        )

    neut_candidates.sort(key=lambda r: (r["match_distance"], r["compound_id"]))
    neutral_decoys = neut_candidates[:25]
    if len(neutral_decoys) < 25:
        raise RuntimeError(f"Insufficient neutral EBC-matched decoys: {len(neutral_decoys)} < 25")

    print(
        f"[Q9Y271 benchmark prep] Human CysLT1R -1 actives={len(actives)} (from {len(pool_actives)} scaffolds), "
        f"human inactives={len(inactives)}, -1 matched decoys={len(matched_decoys)}, "
        f"neutral EBC decoys={len(neutral_decoys)}",
        flush=True,
    )

    # Map existing v1 prepared ligands for bit-identical reuse if state_id & ph7_4_smiles match
    v1_by_key: dict[tuple[str, str], dict[str, str]] = {}
    if V1_LIB_CSV.is_file():
        with V1_LIB_CSV.open("r", encoding="utf-8", newline="") as handle:
            for vr in csv.DictReader(handle):
                v1_by_key[(vr["state_id"], vr["ph7_4_smiles"])] = vr

    all_entries = actives + inactives + matched_decoys + neutral_decoys
    PREP_V2_DIR.mkdir(parents=True, exist_ok=True)
    lib_out_rows: list[dict[str, Any]] = []
    fallback_count = 0
    max_drift = 0.0
    reused_prep = 0

    for idx, entry in enumerate(all_entries, start=1):
        sid = f"{entry['role']}__{entry['compound_id']}"
        v1_hit = v1_by_key.get((sid, entry["ph7_4_smiles"]))
        if v1_hit and (ROOT / v1_hit["sdf"]).is_file() and (ROOT / v1_hit["pdbqt"]).is_file():
            dst_sdf = PREP_V2_DIR / f"{sid}.sdf"
            dst_pdbqt = PREP_V2_DIR / f"{sid}.pdbqt"
            shutil.copy2(ROOT / v1_hit["sdf"], dst_sdf)
            shutil.copy2(ROOT / v1_hit["pdbqt"], dst_pdbqt)
            ff = v1_hit["force_field"]
            fb = v1_hit["fallback_used"] == "True"
            sdf_sha = sha256_file(dst_sdf)
            pdbqt_sha = sha256_file(dst_pdbqt)
            reused_prep += 1
        else:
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
                PREP_V2_DIR,
                num_confs=10,
                seed=20261204,
                max_iters=1000,
                allow_unspecified_stereo=True,
                rigid_macrocycles=True,
            )
            dst_sdf = Path(res["artifacts"]["sdf"])
            dst_pdbqt = Path(res["artifacts"]["pdbqt"])
            ff = res["conformer_generation"]["force_field"]
            fb = bool(res["conformer_generation"]["fallback_used"])
            sdf_sha = res["artifacts"]["sdf_sha256"]
            pdbqt_sha = res["artifacts"]["pdbqt_sha256"]
            max_drift = max(max_drift, float(res["roundtrip_verification"]["max_heavy_atom_drift_angstrom"]))
        if fb:
            fallback_count += 1

        lib_out_rows.append(
            {
                "state_id": sid,
                "compound_id": entry["compound_id"],
                "pref_name": entry["pref_name"],
                "role": entry["role"],
                "label": entry["label"],
                "pic50_value": entry["pic50_value"],
                "ic50_um": entry["ic50_um"],
                "qualifying_aid": entry.get("qualifying_aid", ""),
                "qualifying_activity_name": entry.get("qualifying_activity_name", ""),
                "qualifying_assay_name": entry.get("qualifying_assay_name", ""),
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
                "force_field": ff,
                "fallback_used": fb,
                "sdf": str(dst_sdf.resolve().relative_to(ROOT.resolve())),
                "pdbqt": str(dst_pdbqt.resolve().relative_to(ROOT.resolve())),
                "sdf_sha256": sdf_sha,
                "pdbqt_sha256": pdbqt_sha,
            }
        )

    with OUT_LIB_V2_CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lib_out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(lib_out_rows)

    manifest_v2 = {
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "enrichment_q9y271_pubchem_manifest",
        "target_accession": "Q9Y271",
        "receptor_uniprot_match": "CLTR1_HUMAN (PDB: 6RZ4)",
        "accepted_human_active_aids": HUMAN_CYSLT1R_ACTIVE_AIDS,
        "accepted_human_inactive_only_aids": HUMAN_CYSLT1R_INACTIVE_ONLY_AIDS,
        "rejected_aids_audit": rejected_audit,
        "files": {
            "aids_concise": {"path": str(AIDS_CONCISE_RAW.relative_to(ROOT)), "sha256": sha256_file(AIDS_CONCISE_RAW)},
            "q9y271_properties": {"path": str(Q9Y_PROPS_RAW.relative_to(ROOT)), "sha256": sha256_file(Q9Y_PROPS_RAW)},
            "monoacid_decoy_pool": {"path": str(DECOY_POOL_RAW.relative_to(ROOT)), "sha256": sha256_file(DECOY_POOL_RAW)},
            "neutral_ebc_decoy_pool": {"path": str(NEUTRAL_DECOY_POOL_RAW.relative_to(ROOT)), "sha256": sha256_file(NEUTRAL_DECOY_POOL_RAW)},
        },
    }
    with MANIFEST_V2_JSON.open("x", encoding="utf-8") as handle:
        json.dump(manifest_v2, handle, indent=2)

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

    prep_v2 = {
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "enrichment_q9y271_prep",
        "target_accession": "Q9Y271",
        "receptor_uniprot_match": "CLTR1_HUMAN (PDB: 6RZ4)",
        "curation_policy": "Explicitly curated human-only CysLT1R binding/antagonism PubChem BioAssays (zero non-human, zero release-assay, zero agonist, zero unknown-origin, zero mismatched-subtype AIDs)",
        "pubchem_manifest_v2": str(MANIFEST_V2_JSON.relative_to(ROOT)),
        "reused_bit_identical_v1_ligands": reused_prep,
        "newly_prepared_ligands": len(all_entries) - reused_prep,
        "cohort_property_matching": {
            "active_diverse": _stats_group(actives),
            "matched_decoy": _stats_group(matched_decoys),
            "confirmed_inactive": _stats_group(inactives),
            "neutral_ebc_matched_decoy": _stats_group(neutral_decoys),
        },
        "qualifying_active_aids_used": sorted({a["qualifying_aid"] for a in actives}, key=int),
        "qualifying_inactive_aids_used": sorted({x["qualifying_aid"] for x in inactives}, key=int),
        "zafirlukast_cid_5717_in_actives": any(x["compound_id"] == "CID_5717" for x in actives),
        "montelukast_cid_5281040_in_actives": any(x["compound_id"] == "CID_5281040" for x in actives),
        "fallback_uff_count": fallback_count,
        "max_roundtrip_drift_angstrom_newly_prepared": round(max_drift, 6),
        "library_csv": str(OUT_LIB_V2_CSV.relative_to(ROOT)),
        "library_csv_sha256": sha256_file(OUT_LIB_V2_CSV),
    }
    with OUT_PREP_V2_JSON.open("x", encoding="utf-8") as handle:
        json.dump(prep_v2, handle, indent=2)

    print(
        f"[Q9Y271 benchmark prep] Complete: {len(lib_out_rows)} ligands (reused={reused_prep}, new={len(all_entries)-reused_prep}) | "
        f"Active AIDs={prep_v2['qualifying_active_aids_used']} | "
        f"Zafirlukast={prep_v2['zafirlukast_cid_5717_in_actives']}, Montelukast={prep_v2['montelukast_cid_5281040_in_actives']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
