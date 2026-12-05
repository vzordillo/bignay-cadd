"""Extract all 87 thesis Appendix A/B compounds, fetch PubChem metadata, and write M01 audit records."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.compounds import (
    audit_compound_library,
    extract_appendix_a,
    extract_appendix_b,
    fetch_pubchem_properties,
    sha256_file,
)


def _find_thesis_pdf() -> Path:
    matches = sorted((ROOT / "docs").glob("Baylon*.pdf"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 Baylon*.pdf under docs/, found: {matches}")
    return matches[0]


def _write_csv(path: Path, rows: list[dict], *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["extract", "fetch", "audit", "all"], default="all")
    parser.add_argument("--thesis-pdf", type=Path, default=None)
    parser.add_argument("--pypdf-dir", type=Path, default=ROOT / "tools" / "pdf-reader")
    parser.add_argument(
        "--appendix-cache",
        type=Path,
        default=ROOT / "outputs" / "thesis_extraction" / "thesis_appendix_a_b.json",
    )
    parser.add_argument(
        "--pubchem-cache",
        type=Path,
        default=ROOT / "inputs" / "raw" / "pubchem" / "library_87_properties.json",
    )
    parser.add_argument(
        "--pubchem-manifest",
        type=Path,
        default=ROOT / "records" / "curation" / "pubchem_library_87_manifest.json",
    )
    parser.add_argument(
        "--library-csv",
        type=Path,
        default=ROOT / "records" / "curation" / "compound_library.csv",
    )
    parser.add_argument(
        "--appendix-b-csv",
        type=Path,
        default=ROOT / "records" / "curation" / "thesis_appendix_b_historical.csv",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=ROOT / "records" / "curation" / "compound_library.json",
    )
    parser.add_argument(
        "--plant-audit-csv",
        type=Path,
        default=ROOT / "records" / "curation" / "plant_occurrence_audit.csv",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing audit outputs.")
    args = parser.parse_args()

    thesis_pdf = args.thesis_pdf if args.thesis_pdf is not None else _find_thesis_pdf()

    if args.mode in {"extract", "all"}:
        if args.appendix_b_csv.exists() or args.appendix_cache.exists():
            raise FileExistsError("Appendix extraction output already exists; refusing overwrite.")
        appendix_a = extract_appendix_a(thesis_pdf, pypdf_dir=args.pypdf_dir)
        appendix_b, b_summary = extract_appendix_b(thesis_pdf, pypdf_dir=args.pypdf_dir)
        args.appendix_cache.parent.mkdir(parents=True, exist_ok=True)
        with args.appendix_cache.open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "thesis_pdf_name": thesis_pdf.name,
                    "thesis_pdf_sha256": sha256_file(thesis_pdf),
                    "appendix_a": appendix_a,
                    "appendix_b": appendix_b,
                    "appendix_b_summary": b_summary,
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        _write_csv(args.appendix_b_csv, appendix_b)
        print(
            f"Extracted {len(appendix_a)} Appendix A and {len(appendix_b)} Appendix B rows; "
            f"tie discrepancies={b_summary['rank_tie_discrepancy_count']}, "
            f"positive vina={b_summary['positive_vina_entries']}"
        )

    if args.mode in {"fetch", "all"}:
        data = json.loads(args.appendix_cache.read_text(encoding="utf-8"))
        cids = [int(row["pubchem_cid"]) for row in data["appendix_a"]]
        props, manifest = fetch_pubchem_properties(
            cids,
            args.pubchem_cache,
            args.pubchem_manifest,
            repo_root=ROOT,
        )
        print(f"Cached PubChem properties for {len(props)} unique CIDs -> {args.pubchem_cache}")

    if args.mode in {"audit", "all"}:
        if not args.overwrite:
            for out_path in (args.library_csv, args.audit_json):
                if out_path.exists():
                    raise FileExistsError(f"Audit output already exists; refusing overwrite: {out_path}")
        data = json.loads(args.appendix_cache.read_text(encoding="utf-8"))
        pub_props = json.loads(args.pubchem_cache.read_text(encoding="utf-8"))["PropertyTable"]["Properties"]
        pub_manifest = json.loads(args.pubchem_manifest.read_text(encoding="utf-8"))

        library_rows, _, audit = audit_compound_library(
            data["appendix_a"],
            data["appendix_b"],
            data["appendix_b_summary"],
            pub_props,
            pub_manifest,
        )
        if args.plant_audit_csv.is_file():
            with args.plant_audit_csv.open("r", encoding="utf-8", newline="") as handle:
                plant_by_code = {r["code"]: r["documented_in_plants_np_db"] for r in csv.DictReader(handle)}
            enriched_rows: list[dict] = []
            for row in library_rows:
                out_row: dict = {}
                for k, v in row.items():
                    out_row[k] = v
                    if k == "cid_name_match_flag":
                        out_row["documented_in_plants"] = plant_by_code.get(row["code"], "")
                enriched_rows.append(out_row)
            library_rows = enriched_rows
        _write_csv(args.library_csv, library_rows, overwrite=args.overwrite)
        mode = "w" if args.overwrite else "x"
        with args.audit_json.open(mode, encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
            handle.write("\n")
        print(json.dumps({"counts": audit["counts"]}, indent=2))


if __name__ == "__main__":
    main()
