"""Run ADMET-AI predicted pharmacokinetics and toxicity profiling across all 87 compounds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.ligand import CURATED_STEREO_OVERRIDES

LIBRARY_CSV = ROOT / "records" / "curation" / "compound_library.csv"
PLANT_CSV = ROOT / "records" / "curation" / "plant_occurrence_audit.csv"
SCREENING_CSV = ROOT / "records" / "screening" / "screening_87_vina_dry.csv"
OUT_CSV = ROOT / "records" / "screening" / "admet_ai_87.csv"
OUT_JSON = ROOT / "records" / "screening" / "admet_ai_87.json"
METADATA_COLS: tuple[str, ...] = (
    "code",
    "source_name",
    "pubchem_cid",
    "modeled_pubchem_cid",
    "documented_in_plants",
    "exact_cid_plant_np_hit",
    "refined_branch_rank",
    "canonical_smiles_input",
)
LEGACY_METADATA_SKIP: frozenset[str] = frozenset(
    {
        *METADATA_COLS,
        "pareto_front1_phyto67",
        "strict_phyto_shortlist_pass",
    }
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Refresh metadata and summary records from cached ADMET-AI v2.0.1 ensemble predictions without invoking PyTorch.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing ADMET-AI CSV/JSON outputs.")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError(f"Refusing to overwrite existing ADMET-AI outputs: {OUT_CSV} / {OUT_JSON}")

    with LIBRARY_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = list(csv.DictReader(handle))
    with PLANT_CSV.open("r", encoding="utf-8", newline="") as handle:
        plant_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with SCREENING_CSV.open("r", encoding="utf-8", newline="") as handle:
        screen_by_code = {
            r["parent_code"]: r
            for r in csv.DictReader(handle)
            if r["in_refined_ph7_4_branch"].strip().lower() == "true"
        }

    if args.from_cache:
        if not OUT_CSV.is_file():
            raise FileNotFoundError(f"Cached ADMET-AI CSV not found for --from-cache: {OUT_CSV}")
        with OUT_CSV.open("r", encoding="utf-8", newline="") as handle:
            cached_rows = list(csv.DictReader(handle))
        cached_by_code = {r["code"]: r for r in cached_rows}
        pred_cols = [c for c in cached_rows[0].keys() if c not in LEGACY_METADATA_SKIP]
        admet_version = "2.0.1"
        torch_version = "2.15.0"
        if OUT_JSON.is_file():
            prev_json = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            admet_version = str(prev_json.get("tool", {}).get("version", admet_version))
            torch_version = str(prev_json.get("tool", {}).get("torch_version", torch_version))
        merged_rows: list[dict[str, Any]] = []
        for lrow in lib_rows:
            code = lrow["code"]
            sr = screen_by_code[code]
            pl = plant_by_code[code]
            crow = cached_by_code[code]
            modeled_cid = (
                int(CURATED_STEREO_OVERRIDES[code]["curated_pubchem_cid"])
                if code in CURATED_STEREO_OVERRIDES
                else int(lrow["pubchem_cid"])
            )
            rec: dict[str, Any] = {
                "code": code,
                "source_name": lrow["source_name"],
                "pubchem_cid": lrow["pubchem_cid"],
                "modeled_pubchem_cid": modeled_cid,
                "documented_in_plants": lrow.get("documented_in_plants", ""),
                "exact_cid_plant_np_hit": pl.get("exact_cid_plant_np_hit", ""),
                "refined_branch_rank": sr["refined_branch_rank"],
                "canonical_smiles_input": crow["canonical_smiles_input"],
            }
            for col in pred_cols:
                rec[col] = round(float(crow[col]), 6)
            merged_rows.append(rec)
    else:
        import admet_ai
        from admet_ai import ADMETModel
        import torch

        torch.set_num_threads(1)
        smiles_list = [
            str(CURATED_STEREO_OVERRIDES[r["code"]]["smiles"]) if r["code"] in CURATED_STEREO_OVERRIDES else r["smiles"]
            for r in lib_rows
        ]
        model = ADMETModel(num_workers=0)
        preds = model.predict(smiles_list)
        if not isinstance(preds, pd.DataFrame):
            raise RuntimeError("Unexpected non-DataFrame output from ADMETModel.predict")
        if len(preds) != len(lib_rows):
            raise AssertionError(f"Expected {len(lib_rows)} prediction rows, got {len(preds)}")
        pred_cols = list(preds.columns)
        admet_version = str(getattr(admet_ai, "__version__", "2.0.1"))
        torch_version = str(torch.__version__)
        merged_rows = []
        for lrow, smi_in, (_, prow) in zip(lib_rows, smiles_list, preds.iterrows()):
            code = lrow["code"]
            sr = screen_by_code[code]
            pl = plant_by_code[code]
            modeled_cid = (
                int(CURATED_STEREO_OVERRIDES[code]["curated_pubchem_cid"])
                if code in CURATED_STEREO_OVERRIDES
                else int(lrow["pubchem_cid"])
            )
            rec = {
                "code": code,
                "source_name": lrow["source_name"],
                "pubchem_cid": lrow["pubchem_cid"],
                "modeled_pubchem_cid": modeled_cid,
                "documented_in_plants": lrow.get("documented_in_plants", ""),
                "exact_cid_plant_np_hit": pl.get("exact_cid_plant_np_hit", ""),
                "refined_branch_rank": sr["refined_branch_rank"],
                "canonical_smiles_input": smi_in,
            }
            for col in pred_cols:
                val = prow[col]
                rec[col] = round(float(val), 6) if isinstance(val, (int, float, np.floating, np.integer)) else val
            merged_rows.append(rec)

    merged_rows.sort(
        key=lambda r: (
            float(r["refined_branch_rank"]) if r["refined_branch_rank"] != "" else 9999.0,
            r["code"],
        )
    )

    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(merged_rows[0].keys()))
        writer.writeheader()
        writer.writerows(merged_rows)

    def _cnt_ge(col: str, thr: float = 0.5, subset: list[dict[str, Any]] | None = None) -> int | None:
        pool = subset if subset is not None else merged_rows
        if col not in pool[0]:
            return None
        return sum(1 for r in pool if float(r[col]) >= thr)

    plant_yes = [r for r in merged_rows if r.get("documented_in_plants") == "Yes"]
    key_codes = ["PRA", "EBC", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "DPR", "PHL", "LRG", "DBA", "UBS"]
    by_code = {r["code"]: r for r in merged_rows}

    key_endpoints = [
        c
        for c in (
            "HIA_Hou",
            "Bioavailability_Ma",
            "Caco2_Wang",
            "BBB_Martins",
            "PAMPA_NCATS",
            "CYP3A4_Veith",
            "CYP2D6_Veith",
            "hERG",
            "AMES",
            "DILI",
            "ClinTox",
            "Solubility_AqSolDB",
            "PPBR_AZ",
            "Clearance_Hepatocyte_AZ",
            "Half_Life_Obach",
            "QED",
        )
        if c in merged_rows[0]
    ]

    key_profiles = {
        c: {
            "source_name": by_code[c]["source_name"],
            "documented_in_plants": by_code[c].get("documented_in_plants", ""),
            "refined_branch_rank": by_code[c]["refined_branch_rank"],
            **{ep: by_code[c][ep] for ep in key_endpoints},
        }
        for c in key_codes
        if c in by_code
    }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "M07b",
        "admet_ml_status": "completed_local_eval_venv_admet_ai",
        "tool": {
            "package": "admet-ai",
            "version": admet_version,
            "runtime_environment": "tools/eval-venv (isolated from core bignay conda env)",
            "torch_version": torch_version,
            "execution_mode": "cached_ensemble_predictions_metadata_refreshed" if args.from_cache else "live_predict",
        },
        "inputs": {
            "compound_library_csv": str(LIBRARY_CSV.relative_to(ROOT)),
            "compound_library_csv_sha256": _sha256(LIBRARY_CSV),
        },
        "cohort_summary": {
            "total_compounds": len(merged_rows),
            "plant_documented_compounds": len(plant_yes),
            "prediction_column_count": len(pred_cols),
            "herg_ge_0_5_all87": _cnt_ge("hERG", 0.5),
            "ames_ge_0_5_all87": _cnt_ge("AMES", 0.5),
            "dili_ge_0_5_all87": _cnt_ge("DILI", 0.5),
            "clintox_ge_0_5_all87": _cnt_ge("ClinTox", 0.5),
            "hia_ge_0_5_all87": _cnt_ge("HIA_Hou", 0.5),
            "herg_ge_0_5_plant_yes": _cnt_ge("hERG", 0.5, plant_yes),
            "ames_ge_0_5_plant_yes": _cnt_ge("AMES", 0.5, plant_yes),
            "dili_ge_0_5_plant_yes": _cnt_ge("DILI", 0.5, plant_yes),
            "clintox_ge_0_5_plant_yes": _cnt_ge("ClinTox", 0.5, plant_yes),
        },
        "key_endpoints": key_endpoints,
        "key_candidate_profiles": key_profiles,
        "prediction_columns": pred_cols,
        "scientific_caveats": [
            "ADMET-AI endpoints are supervised Chemprop graph neural network probabilities/regressions trained on public datasets (TDC/ADMETlab) and are hypothesis-generating prioritization aids, not experimental ADME or toxicology determinations.",
            "Predicted safety and PK profiles require experimental hERG, microsomal stability, Caco-2/PAMPA, and LC-MS/MS verification.",
            "For LRG (Appendix A CID 45027869 upgraded in 3D docking to stereodefined (+)-(7S,8R,8'R)-lariciresinol 4-O-beta-D-glucopyranoside CID 11972395), all RDKit 2D physicochemical descriptors in ADMET-AI (molecular_weight, logP, tpsa, QED, stereo_centers=8, PAINS/BRENK/NIH) are identical across both CIDs, while cached Chemprop v2.0.1 ensemble probabilities record the Appendix A canonical SMILES input.",
        ],
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": _sha256(OUT_CSV),
        },
    }
    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(
        f"[M07b] Complete: {len(merged_rows)} compounds x {len(pred_cols)} ADMET-AI endpoints | "
        f"EBC hERG={key_profiles['EBC'].get('hERG')}, AMES={key_profiles['EBC'].get('AMES')}, "
        f"DILI={key_profiles['EBC'].get('DILI')}, HIA={key_profiles['EBC'].get('HIA_Hou')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
