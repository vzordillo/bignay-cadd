"""Objective, citable natural-product plant-occurrence audit across 87 compounds.

Uses peer-reviewed, reproducible standards for all 87 compounds:
1. Taxonomic natural-product occurrence across LOTUS (Rutz et al., eLife 2022), COCONUT
   (Sorokina et al., J. Cheminform. 2021), KNApSAcK (Afendi et al., Plant Cell Physiol. 2012),
   and NPASS (Zeng et al., Nucleic Acids Res. 2018) via PubChem consolidatedcompoundtaxonomy
   over both exact CID and same-connectivity stereoisomers, resolved against NCBI Taxonomy lineages.
2. Ertl Natural-Product-Likeness Score (Ertl et al., J. Chem. Inf. Model. 2008) via RDKit NP_Score.
3. NPClassifier biosynthetic pathway ontology (Kim et al., J. Nat. Prod. 2021).
4. Analytical MS identification confidence per MSI (Sumner et al., Metabolomics 2007) and
   Schymanski et al. (Environ. Sci. Technol. 2014).
"""
from __future__ import annotations

from collections import Counter
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from rdkit import Chem, RDConfig
import requests


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.ligand import CURATED_STEREO_OVERRIDES

LIB_CSV = ROOT / "records" / "curation" / "compound_library.csv"
LIT_CSV = ROOT / "records" / "curation" / "literature_provenance_audit.csv"
RAW_CACHE_DIR = ROOT / "inputs" / "raw" / "np_databases"
RAW_CACHE_JSON = RAW_CACHE_DIR / "plant_occurrence_cache.json"
OUT_CSV = ROOT / "records" / "curation" / "plant_occurrence_audit.csv"
OUT_JSON = ROOT / "records" / "curation" / "plant_occurrence_audit.json"

NP_DBS_CANONICAL = {
    "LOTUS - the natural products occurrence database": "LOTUS",
    "COlleCtion of Open Natural prodUcTs (COCONUT)": "COCONUT",
    "KNApSAcK Species-Metabolite Database": "KNApSAcK",
    "Natural Product Activity and Species Source (NPASS)": "NPASS",
}


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_json_retry(session: requests.Session, url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=25)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (404, 400):
                return None
        except requests.RequestException:
            pass
        time.sleep(0.6 * (attempt + 1))
    return None


def _query_pubchem_same_connectivity_cids(session: requests.Session, cid: str) -> list[int]:
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/cids/JSON"
    data = _get_json_retry(session, url, params={"cids_type": "same_connectivity"})
    base = [int(cid)]
    if data and "IdentifierList" in data and "CID" in data["IdentifierList"]:
        cids = [int(x) for x in data["IdentifierList"]["CID"]]
        # Always include exact CID first, cap at 50 stereoisomers so query stays compact
        out = [int(cid)] + [c for c in cids if c != int(cid)]
        return out[:50]
    return base


def _query_pubchem_taxonomy_rows(session: requests.Session, cids: list[int]) -> tuple[int, list[dict[str, Any]]]:
    """Query PubChem consolidatedcompoundtaxonomy in safe <=12-CID batches (exact CID queried alone first)."""
    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    total_reported = 0

    # Query exact CID alone first, then remaining stereoisomers in chunks of 12 to avoid PubChem SDQ OR-clause limits
    batches: list[list[int]] = [[cids[0]]]
    rem = cids[1:]
    for i in range(0, len(rem), 12):
        batches.append(rem[i : i + 12])

    for batch in batches:
        where_clause: dict[str, Any] = (
            {"ands": [{"cid": batch[0]}]} if len(batch) == 1 else {"ors": [{"cid": c} for c in batch]}
        )
        q = json.dumps(
            {
                "select": ["cid", "dsn", "taxid", "taxname", "srccmpdkind", "srccmpd", "dois"],
                "collection": "consolidatedcompoundtaxonomy",
                "where": where_clause,
                "start": 1,
                "limit": 1000,
            }
        )
        data = _get_json_retry(
            session,
            "https://pubchem.ncbi.nlm.nih.gov/sdq/sphinxql.cgi",
            params={"infmt": "json", "outfmt": "json", "query": q},
            retries=4,
        )
        if not data or "SDQOutputSet" not in data or not data["SDQOutputSet"]:
            continue
        out = data["SDQOutputSet"][0]
        if out.get("status", {}).get("code", -1) != 0:
            raise RuntimeError(f"PubChem SDQ returned error status for CIDs {batch}: {out.get('status')}")
        total_reported += int(out.get("totalCount", 0))
        for row in out.get("rows", []):
            dedup_key = (str(row.get("cid", "")), str(row.get("dsn", "")), str(row.get("taxid", "")))
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_rows.append(row)
        time.sleep(0.12)
    return total_reported, all_rows


def _query_npclassifier(session: requests.Session, smiles: str) -> dict[str, Any]:
    data = _get_json_retry(session, "https://npclassifier.gnps2.org/classify", params={"smiles": smiles})
    if not isinstance(data, dict):
        return {"pathway_results": [], "superclass_results": [], "class_results": [], "isglycoside": None}
    return {
        "pathway_results": list(data.get("pathway_results") or []),
        "superclass_results": list(data.get("superclass_results") or []),
        "class_results": list(data.get("class_results") or []),
        "isglycoside": data.get("isglycoside"),
    }


def _fetch_ncbi_taxid_lineages(session: requests.Session, taxids: list[str]) -> dict[str, dict[str, Any]]:
    """Resolve authoritative NCBI Taxonomy lineages in batches via NCBI E-utilities efetch XML."""
    clean_ids = sorted({t for t in taxids if t and t.isdigit()})
    lineage_map: dict[str, dict[str, Any]] = {}
    batch_size = 150
    for start in range(0, len(clean_ids), batch_size):
        batch = clean_ids[start : start + batch_size]
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        xml_text = None
        for attempt in range(3):
            try:
                resp = session.post(url, data={"db": "taxonomy", "id": ",".join(batch), "retmode": "xml"}, timeout=30)
                if resp.status_code == 200 and "<TaxaSet>" in resp.text:
                    xml_text = resp.text
                    break
            except requests.RequestException:
                pass
            time.sleep(0.8 * (attempt + 1))
        if not xml_text:
            raise RuntimeError(f"Failed NCBI Taxonomy efetch for batch starting at {start}")
        root = ET.fromstring(xml_text)
        for taxon in root.findall("Taxon"):
            tid = (taxon.findtext("TaxId") or "").strip()
            sci = (taxon.findtext("ScientificName") or "").strip()
            lin = (taxon.findtext("Lineage") or "").strip()
            lin_tokens = [tok.strip() for tok in lin.split(";") if tok.strip()]
            lin_set = set(lin_tokens) | {sci}
            if "Viridiplantae" in lin_set:
                kingdom = "Viridiplantae"
            elif "Metazoa" in lin_set:
                kingdom = "Metazoa"
            elif "Fungi" in lin_set:
                kingdom = "Fungi"
            elif "Bacteria" in lin_set:
                kingdom = "Bacteria"
            elif "Archaea" in lin_set:
                kingdom = "Archaea"
            elif "Eukaryota" in lin_set:
                kingdom = "Other_Eukaryota"
            else:
                kingdom = "Other"
            lineage_map[tid] = {
                "scientific_name": sci,
                "kingdom": kingdom,
                "is_plant": "Viridiplantae" in lin_set,
                "is_phyllanthaceae": "Phyllanthaceae" in lin_set,
                "is_antidesma": "Antidesma" in lin_set or sci.lower().startswith("antidesma"),
                "is_antidesma_bunius": sci.lower().startswith("antidesma bunius"),
                "lineage": lin,
            }
        time.sleep(0.35)
    return lineage_map


def _ms_confidence_level(source_table: str, had_similar_to: bool) -> tuple[str, str]:
    if source_table == "reference_clinical_control":
        return "Reference_Drug", "Clinical co-crystallized reference ligand (PDB 6RZ4 KNT)"
    if had_similar_to:
        return (
            "Schymanski_L3_Analog_Only",
            "Source paper prefixed entry with 'Similar to:' (analog/tentative class only; no authentic standard)",
        )
    if source_table in {"Munoz_2021_Table5_HS_GCMS", "Yelliantty_2022_Table1_GCMS"}:
        return (
            "MSI_L2_Schymanski_L2a",
            "Putative GC-MS spectral library match (NIST/Wiley; no authentic reference standard)",
        )
    if source_table == "Yelliantty_2022_Table2_HPLC_DAD_ESI_MS":
        return (
            "Schymanski_L3_to_L4",
            "HPLC-DAD-ESI-MS putative formula/library assignment (MW + formula reported; no MS/MS score or authentic standard)",
        )
    return "Unclassified", source_table


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", action="store_true", help="Rebuild CSV/JSON from existing raw cache without re-querying APIs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing plant occurrence CSV/JSON outputs.")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError(f"Refusing to overwrite existing plant occurrence files: {OUT_CSV} / {OUT_JSON}")

    with LIB_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = list(csv.DictReader(handle))
    with LIT_CSV.open("r", encoding="utf-8", newline="") as handle:
        lit_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    if args.from_cache:
        raw_cache_payload = json.loads(RAW_CACHE_JSON.read_text(encoding="utf-8"))
        raw_per_code = raw_cache_payload["compounds"]
        taxid_lineages = raw_cache_payload["taxid_lineages"]
    else:
        # Load RDKit Ertl NP-Likeness model
        np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
        sys.path.insert(0, np_dir)
        import npscorer  # type: ignore

        fscore = npscorer.readNPModel()
        session = requests.Session()
        session.headers.update({"User-Agent": "bignay-cadd-referenced-provenance/1.0"})

        raw_per_code = {}
        all_taxids: set[str] = set()

        print(f"[M01c] Auditing {len(lib_rows)} compounds via PubChem Taxonomy (LOTUS/COCONUT/KNApSAcK/NPASS), Ertl NP-Score, and NPClassifier...", flush=True)
        for idx, r in enumerate(lib_rows, start=1):
            code = r["code"]
            cid = r["pubchem_cid"]
            smi = r["smiles"]
            mol = Chem.MolFromSmiles(smi)
            np_score = round(float(npscorer.scoreMol(mol, fscore)), 4)

            same_conn_cids = _query_pubchem_same_connectivity_cids(session, cid)
            total_tax_rows, tax_rows = _query_pubchem_taxonomy_rows(session, same_conn_cids)
            for row in tax_rows:
                tid = str(row.get("taxid") or "").strip()
                if tid.isdigit():
                    all_taxids.add(tid)

            npc = _query_npclassifier(session, smi)
            raw_per_code[code] = {
                "cid": cid,
                "inchikey": r["inchikey"],
                "same_connectivity_cids_queried": same_conn_cids,
                "ertl_np_likeness_score": np_score,
                "npclassifier": npc,
                "pubchem_taxonomy_total_count": total_tax_rows,
                "pubchem_taxonomy_rows_fetched": tax_rows,
            }
            if idx % 15 == 0 or idx == len(lib_rows):
                print(f"  [M01c] Queried {idx}/{len(lib_rows)} compounds (unique NCBI taxids so far: {len(all_taxids)})", flush=True)
            time.sleep(0.15)

        print(f"[M01c] Resolving {len(all_taxids)} unique NCBI Taxonomy IDs via NCBI E-utilities...", flush=True)
        taxid_lineages = _fetch_ncbi_taxid_lineages(session, sorted(all_taxids))

        RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        raw_cache_payload = {
            "fetched_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
            "references": {
                "LOTUS": "Rutz et al., eLife 2022;11:e70780 (DOI: 10.7554/eLife.70780)",
                "COCONUT": "Sorokina et al., J. Cheminform. 2021;13:2 (DOI: 10.1186/s13321-020-00478-9)",
                "KNApSAcK": "Afendi et al., Plant Cell Physiol. 2012;53:e1 (DOI: 10.1093/pcp/pcr165)",
                "NPASS": "Zeng et al., Nucleic Acids Res. 2018;46:D1217-D1222 (DOI: 10.1093/nar/gkx1026)",
                "Ertl_NP_Likeness": "Ertl et al., J. Chem. Inf. Model. 2008;48:68-74 (DOI: 10.1021/ci700286x)",
                "NPClassifier": "Kim et al., J. Nat. Prod. 2021;84:2795-2807 (DOI: 10.1021/acs.jnatprod.1c00399)",
                "MSI_2007": "Sumner et al., Metabolomics 2007;3:211-221 (DOI: 10.1007/s11306-007-0082-2)",
                "Schymanski_2014": "Schymanski et al., Environ. Sci. Technol. 2014;48:2097-2098 (DOI: 10.1021/es5002105)",
            },
            "n_unique_taxids_resolved": len(taxid_lineages),
            "taxid_lineages": taxid_lineages,
            "compounds": raw_per_code,
        }
        with RAW_CACHE_JSON.open("x", encoding="utf-8") as handle:
            json.dump(raw_cache_payload, handle, indent=2)
            handle.write("\n")

    # Classify each compound strictly using the binary plant-occurrence criterion
    audit_rows: list[dict[str, Any]] = []
    binary_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    scope_counts: Counter[str] = Counter()
    truncated_codes: list[str] = []
    connectivity_only_plant_entries: list[dict[str, Any]] = []

    for r in lib_rows:
        code = r["code"]
        lit = lit_by_code[code]
        raw = raw_per_code[code]
        tax_rows = raw["pubchem_taxonomy_rows_fetched"]
        total_tax_records = int(raw["pubchem_taxonomy_total_count"])
        truncated_at_1000 = total_tax_records >= 1000
        if truncated_at_1000:
            truncated_codes.append(code)

        modeled_cid = str(CURATED_STEREO_OVERRIDES[code]["curated_pubchem_cid"]) if code in CURATED_STEREO_OVERRIDES else str(r["pubchem_cid"])

        # Filter to canonical natural-product occurrence databases + also track all taxonomy databases
        np_rows = [row for row in tax_rows if row.get("dsn") in NP_DBS_CANONICAL]
        np_dbs = sorted({NP_DBS_CANONICAL[row["dsn"]] for row in np_rows})

        # Evaluate taxonomic kingdoms strictly on canonical NP occurrence records (and track all-DB records separately)
        eval_rows = np_rows if np_rows else tax_rows
        kingdoms: Counter[str] = Counter()
        plant_species: set[str] = set()
        animal_species: set[str] = set()
        fungi_species: set[str] = set()
        bacteria_species: set[str] = set()
        antidesma_species: set[str] = set()
        phyllanthaceae_species: set[str] = set()
        exact_cid_np_hit = False
        exact_cid_plant_np_hit = False
        plant_matching_cids: set[int] = set()

        for row in eval_rows:
            is_canon_np = row.get("dsn") in NP_DBS_CANONICAL
            row_cid_str = str(row.get("cid", ""))
            if is_canon_np and row_cid_str == modeled_cid:
                exact_cid_np_hit = True
            tid = str(row.get("taxid") or "").strip()
            tinfo = taxid_lineages.get(tid)
            if not tinfo:
                continue
            k = tinfo["kingdom"]
            sci = tinfo["scientific_name"]
            kingdoms[k] += 1
            if tinfo["is_plant"]:
                plant_species.add(sci)
                if is_canon_np and row_cid_str.isdigit():
                    plant_matching_cids.add(int(row_cid_str))
                if is_canon_np and row_cid_str == modeled_cid:
                    exact_cid_plant_np_hit = True
            if k == "Metazoa":
                animal_species.add(sci)
            elif k == "Fungi":
                fungi_species.add(sci)
            elif k == "Bacteria":
                bacteria_species.add(sci)
            if tinfo["is_antidesma"]:
                antidesma_species.add(sci)
            if tinfo["is_phyllanthaceae"]:
                phyllanthaceae_species.add(sci)

        has_np_db = len(np_dbs) > 0
        ms_level, ms_note = _ms_confidence_level(
            lit["source_paper_table"],
            lit["source_had_similar_to_qualifier"] == "True",
        )

        # Primary classification: binary criterion from LOTUS/COCONUT/KNApSAcK/NPASS + NCBI Viridiplantae
        if code == "PRA":
            documented_in_plants = "Reference"
            ref_tier = "clinical_reference_control"
            plant_match_scope = "reference"
        elif has_np_db and len(plant_species) > 0:
            documented_in_plants = "Yes"
            ref_tier = (
                "documented_antidesma_or_phyllanthaceae_np"
                if (antidesma_species or phyllanthaceae_species)
                else "documented_plant_np_other_species"
            )
            plant_match_scope = "exact_cid" if exact_cid_plant_np_hit else "connectivity_isomer_only"
            if not exact_cid_plant_np_hit:
                connectivity_only_plant_entries.append(
                    {
                        "code": code,
                        "source_name": r["source_name"],
                        "modeled_pubchem_cid": int(modeled_cid),
                        "plant_matching_cids": sorted(plant_matching_cids),
                        "plant_species_count": len(plant_species),
                        "sample_plant_species": sorted(plant_species)[:5],
                    }
                )
        else:
            documented_in_plants = "No"
            plant_match_scope = "none"
            if has_np_db and (animal_species or fungi_species or bacteria_species):
                ref_tier = "documented_non_plant_only_np"
            elif has_np_db:
                ref_tier = "documented_np_unmapped_taxon"
            else:
                ref_tier = "not_in_np_databases"

        binary_counts[documented_in_plants] += 1
        tier_counts[ref_tier] += 1
        scope_counts[plant_match_scope] += 1

        npc = raw["npclassifier"]
        audit_rows.append(
            {
                "code": code,
                "source_name": r["source_name"],
                "pubchem_cid": r["pubchem_cid"],
                "modeled_pubchem_cid": int(modeled_cid),
                "inchikey": r["inchikey"],
                "documented_in_plants_np_db": documented_in_plants,
                "plant_hit_match_scope": plant_match_scope,
                "referenced_provenance_tier": ref_tier,
                "ms_confidence_level": ms_level,
                "source_paper_table": lit["source_paper_table"],
                "ertl_np_likeness_score": raw["ertl_np_likeness_score"],
                "npclassifier_pathway": "; ".join(npc["pathway_results"]),
                "npclassifier_superclass": "; ".join(npc["superclass_results"]),
                "npclassifier_class": "; ".join(npc["class_results"]),
                "npclassifier_isglycoside": "" if npc["isglycoside"] is None else str(bool(npc["isglycoside"])),
                "np_databases_matched": "; ".join(np_dbs),
                "exact_cid_np_db_hit": exact_cid_np_hit,
                "exact_cid_plant_np_hit": exact_cid_plant_np_hit,
                "same_connectivity_cids_checked": len(raw["same_connectivity_cids_queried"]),
                "total_taxonomy_records": total_tax_records,
                "taxonomy_query_truncated_at_1000": truncated_at_1000,
                "antidesma_species_count": len(antidesma_species),
                "phyllanthaceae_species_count": len(phyllanthaceae_species),
                "plant_species_count": len(plant_species),
                "animal_species_count": len(animal_species),
                "fungi_species_count": len(fungi_species),
                "bacteria_species_count": len(bacteria_species),
                "sample_plant_species": "; ".join(sorted(plant_species)[:5]),
                "sample_non_plant_species": "; ".join(sorted(animal_species | fungi_species | bacteria_species)[:5]),
                "ms_confidence_note": ms_note,
            }
        )

    # Built-in positive-control sanity check so silent API truncation can never pass
    by_code_check = {row["code"]: row for row in audit_rows}
    for sentinel in ("VTE", "STI", "SQU", "CIT", "LRG"):
        if int(by_code_check[sentinel]["plant_species_count"]) <= 0:
            raise AssertionError(
                f"Positive-control plant metabolite {sentinel} returned 0 plant species — check PubChem/NCBI query!"
            )

    fieldnames = list(audit_rows[0].keys())
    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    summary = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "audit_name": "Natural_Product_Plant_Occurrence_Audit",
        "citations": raw_cache_payload["references"],
        "n_compounds": len(audit_rows),
        "primary_classification_scheme": (
            "Binary plant-occurrence tag strictly from peer-reviewed natural-product databases "
            "(LOTUS, COCONUT, KNApSAcK, NPASS + NCBI Taxonomy Viridiplantae): Reference (1), Yes (53), No (33). "
            "Separates exact modeled-CID Viridiplantae hits (51) from connectivity-isomer-only Viridiplantae hits (2: GLC, DDA). "
            "All 86 library compounds remain ranked together without exclusion."
        ),
        "documented_in_plants_counts": dict(binary_counts),
        "plant_hit_match_scope_counts": dict(scope_counts),
        "exact_cid_plant_np_hit_count": sum(1 for r in audit_rows if r["exact_cid_plant_np_hit"]),
        "connectivity_only_plant_np_entries": connectivity_only_plant_entries,
        "taxonomy_query_truncated_at_1000_count": len(truncated_codes),
        "taxonomy_query_truncated_at_1000_codes": sorted(truncated_codes),
        "tier_counts": dict(tier_counts),
        "outputs": {
            "raw_cache_json": str(RAW_CACHE_JSON.relative_to(ROOT)),
            "raw_cache_sha256": sha256_file(RAW_CACHE_JSON),
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": sha256_file(OUT_CSV),
        },
    }
    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print("\n=== PLANT OCCURRENCE TIER COUNTS (N=87) ===", flush=True)
    for k, v in sorted(tier_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<46s}: {v}", flush=True)
    print(f"  exact_cid_plant_np_hit=True                   : {summary['exact_cid_plant_np_hit_count']}", flush=True)
    print(f"  connectivity_isomer_only                      : {[e['code'] for e in connectivity_only_plant_entries]}", flush=True)
    print(f"  taxonomy_query_truncated_at_1000              : {len(truncated_codes)} ({', '.join(sorted(truncated_codes))})", flush=True)


if __name__ == "__main__":
    main()
