"""Cross-validate all 87 thesis compounds against primary cited papers: Munoz et al. (2021) and Yelliantty et al. (2022)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
LIB_CSV = ROOT / "records" / "curation" / "compound_library.csv"
MUNOZ_XML = ROOT / "inputs" / "raw" / "literature" / "munoz_2021_pmc_fulltext.xml"
YELL_HTML = ROOT / "inputs" / "raw" / "literature" / "yelliantty_2022_scielo_article_page.html"
OUT_CSV = ROOT / "records" / "curation" / "literature_provenance_audit.csv"
OUT_JSON = ROOT / "records" / "curation" / "literature_provenance_audit.json"

# Explicit synonym map for IUPAC / trivial name translations made by the 2022 thesis when copying Munoz (2021) Table 5
KNOWN_MUNOZ_SYNONYMS: dict[str, str] = {
    "DCM": "(+)-2-Bornanone",
    "EOC": "Octanoic acid ethyl ester",
    "ESA": "Benzoic acid,2-hydroxy-,ethyl ester",
    "EDE": "Decanoic acid, ethyl ester",
    "TDE": "Tetradeecane",
    "GER": "5,9-Undecadien-2-one,6,10-dimethly-,(E)-",
    "ACE": "Acenapthylene",
    "CIA": "2-Propenoic acid, 3 phenyl-, ethyl ester, (E)",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(s: str) -> str:
    s = s.lower()
    s = s.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


class _SimpleHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.tables: list[list[list[str]]] = []
        self.cur_table: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.in_table = True
            self.cur_table = []
        elif tag == "tr" and self.in_table:
            self.in_row = True
            self.cur_row = []
        elif tag in ("td", "th") and self.in_row:
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            self.cur_row.append(" ".join("".join(self.cur_cell).split()))
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if self.cur_row:
                self.cur_table.append(self.cur_row)
        elif tag == "table" and self.in_table:
            self.in_table = False
            if self.cur_table:
                self.tables.append(self.cur_table)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cur_cell.append(data)


def parse_munoz_table5(xml_path: Path) -> list[dict[str, Any]]:
    """Extract Table 5 HS-GC-MS compound rows from the cached Muñoz et al. (2021) XML.

    Args:
        xml_path: Input `xml_path` value.

    Returns:
        Computed result.
    """
    root = ET.parse(xml_path).getroot()
    rows: list[dict[str, Any]] = []
    for tw in root.findall(".//table-wrap"):
        lbl = "".join(tw.find("label").itertext()).strip() if tw.find("label") is not None else ""
        if "Table 5" not in lbl:
            continue
        for idx, tr in enumerate(tw.findall(".//tr")[1:], start=1):
            cells = [" ".join("".join(td.itertext()).split()) for td in tr.findall("./*")]
            if len(cells) >= 4:
                rows.append(
                    {
                        "source_paper": "Munoz_2021_Table5_HS_GCMS",
                        "analytical_method": "Headspace GC-MS (putative spectral library match)",
                        "table_row": idx,
                        "rt_min": cells[0],
                        "metric_area_or_mw": f"area={cells[1]}%",
                        "raw_name": cells[2],
                        "reported_formula": cells[3],
                        "has_similar_to_prefix": False,
                        "ms_id_note": "HS-GC-MS",
                    }
                )
    return rows


def parse_yelliantty_tables(html_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract Table 1 GC-MS and Table 2 HPLC-DAD-ESI-MS rows from Yelliantty et al. (2022).

    Args:
        html_path: Input `html_path` value.

    Returns:
        Computed result.
    """
    parser = _SimpleHTMLTableParser()
    parser.feed(html_path.read_text(encoding="utf-8", errors="replace"))
    if len(parser.tables) < 2:
        raise RuntimeError(f"Expected >=2 tables in Yelliantty HTML, found {len(parser.tables)}")

    t1: list[dict[str, Any]] = []
    for r in parser.tables[0][1:]:
        if len(r) >= 6:
            t1.append(
                {
                    "source_paper": "Yelliantty_2022_Table1_GCMS",
                    "analytical_method": "GC-MS (NIST/Wiley library >=90% match; no authentic standard)",
                    "table_row": r[0],
                    "rt_min": r[1],
                    "raw_name": r[2],
                    "reported_formula": r[3],
                    "metric_area_or_mw": f"rel_abund={r[4]}%",
                    "has_similar_to_prefix": r[2].lower().startswith("similar to"),
                    "ms_id_note": r[5],
                }
            )

    t2: list[dict[str, Any]] = []
    for r in parser.tables[1][1:]:
        if len(r) >= 6:
            t2.append(
                {
                    "source_paper": "Yelliantty_2022_Table2_HPLC_DAD_ESI_MS",
                    "analytical_method": "HPLC-DAD-ESI-MS (tentative MS library match; no authentic standard)",
                    "table_row": r[0],
                    "rt_min": r[1],
                    "raw_name": r[2],
                    "metric_area_or_mw": f"reported_MW={r[3]}",
                    "reported_formula": r[4],
                    "has_similar_to_prefix": r[2].lower().startswith("similar to"),
                    "ms_id_note": r[5],
                }
            )
    return t1, t2


def _strip_similar(name: str) -> str:
    return re.sub(r"^\s*similar\s+to\s*:\s*", "", name, flags=re.IGNORECASE).strip()


def match_thesis_entry(
    code: str,
    thesis_name: str,
    thesis_formula: str,
    munoz_rows: list[dict[str, Any]],
    y1_rows: list[dict[str, Any]],
    y2_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Match a thesis compound entry against extracted primary-literature rows.

    Args:
        code: Input `code` value.
        thesis_name: Input `thesis_name` value.
        thesis_formula: Input `thesis_formula` value.
        munoz_rows: Input `munoz_rows` value.
        y1_rows: Input `y1_rows` value.
        y2_rows: Input `y2_rows` value.

    Returns:
        Computed result.
    """
    all_lit = y1_rows + y2_rows + munoz_rows
    tn = _norm(thesis_name)

    # 1. Exact normalized match (with or without "Similar to:" prefix stripped)
    exact: list[dict[str, Any]] = []
    for lr in all_lit:
        raw_clean = _strip_similar(lr["raw_name"])
        if _norm(raw_clean) == tn:
            exact.append(lr)
    if exact:
        return exact, "exact_name_match"

    # 2. Explicit known Munoz (2021) IUPAC/trivial translation
    if code in KNOWN_MUNOZ_SYNONYMS:
        target = _norm(KNOWN_MUNOZ_SYNONYMS[code])
        m = [lr for lr in munoz_rows if _norm(lr["raw_name"]) == target]
        if m:
            return m, "synonym_translation_from_munoz_2021"

    # 3. High-similarity normalized match (handles typos/spaces/slash aliases in thesis vs paper)
    best_score = 0.0
    best_rows: list[dict[str, Any]] = []
    # Also check slash-split parts of thesis_name (e.g., "(+/-)12(13)-DiHOME /(Z)-12,13-dihydroxy...")
    parts = [_norm(p) for p in thesis_name.split("/") if len(_norm(p)) >= 5]
    parts.append(tn)
    for lr in all_lit:
        ln = _norm(_strip_similar(lr["raw_name"]))
        if not ln or ln == "unknown":
            continue
        sc = max(SequenceMatcher(None, pt, ln).ratio() for pt in parts)
        if ln in tn or tn in ln:
            if min(len(ln), len(tn)) >= 8:
                sc = max(sc, 0.90)
        if sc > best_score:
            best_score = sc
            best_rows = [lr]
        elif abs(sc - best_score) < 1e-9 and sc >= 0.80:
            best_rows.append(lr)

    if best_score >= 0.80:
        return best_rows, f"near_name_match_ratio_{best_score:.2f}"

    return [], "not_located_in_source_tables"


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError("Literature provenance audit already exists; pass --overwrite.")

    munoz_rows = parse_munoz_table5(MUNOZ_XML)
    y1_rows, y2_rows = parse_yelliantty_tables(YELL_HTML)

    with LIB_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = list(csv.DictReader(handle))

    out_rows: list[dict[str, Any]] = []
    counts_by_source: dict[str, int] = {}
    similar_to_dropped: list[dict[str, Any]] = []
    formula_discrepancies: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for r in lib_rows:
        code = r["code"]
        tname = r["source_name"]
        tform = r["formula"]

        if code == "PRA":
            row_out = {
                "code": code,
                "thesis_name": tname,
                "pubchem_cid": r["pubchem_cid"],
                "thesis_formula": tform,
                "literature_match_status": "reference_drug",
                "source_paper_table": "reference_clinical_control",
                "analytical_method": "FDA/PMDA-approved CysLT1R antagonist (6RZ4 co-crystal KNT)",
                "source_table_row": "",
                "source_reported_name": "Pranlukast (KNT)",
                "source_reported_formula": tform,
                "source_rt_min": "",
                "source_metric": "",
                "source_had_similar_to_qualifier": False,
                "formula_matches_source_paper": True,
                "literature_provenance_tier": "clinical_reference_control",
                "audit_notes": "Co-crystallized CysLT1R antagonist reference.",
            }
            out_rows.append(row_out)
            counts_by_source["reference_clinical_control"] = counts_by_source.get("reference_clinical_control", 0) + 1
            continue

        matches, mstatus = match_thesis_entry(code, tname, tform, munoz_rows, y1_rows, y2_rows)
        if matches:
            # Prefer non-"Similar to:" match if multiple rows exist for the exact same compound; keep all sources listed
            primary = sorted(matches, key=lambda x: (x["has_similar_to_prefix"], x["source_paper"]))[0]
            all_sources = "; ".join(sorted({m["source_paper"] for m in matches}))
            had_sim = any(m["has_similar_to_prefix"] for m in matches)
            all_sim = all(m["has_similar_to_prefix"] for m in matches)
            src_form = primary["reported_formula"].replace(" ", "")
            tform_clean = tform.replace(" ", "")
            form_match = src_form.lower() == tform_clean.lower()

            notes: list[str] = []
            if all_sim:
                notes.append("Source paper explicitly qualified entry as 'Similar to: ...'; 2022 thesis dropped qualifier.")
                similar_to_dropped.append(
                    {
                        "code": code,
                        "thesis_name": tname,
                        "source_paper": primary["source_paper"],
                        "source_reported_name": primary["raw_name"],
                        "source_formula": src_form,
                        "thesis_formula": tform_clean,
                        "source_metric": primary["metric_area_or_mw"],
                    }
                )
            elif had_sim:
                notes.append("Appears both directly and with 'Similar to:' qualifier in source table.")
            if not form_match:
                notes.append(f"Formula mismatch: thesis/PubChem={tform_clean} vs source_paper={src_form}.")
                formula_discrepancies.append(
                    {
                        "code": code,
                        "thesis_name": tname,
                        "source_paper": primary["source_paper"],
                        "source_reported_name": primary["raw_name"],
                        "thesis_formula": tform_clean,
                        "source_formula": src_form,
                        "source_metric": primary["metric_area_or_mw"],
                    }
                )
            if r["cid_name_match_flag"] != "matched_token":
                notes.append(f"CID/name flag={r['cid_name_match_flag']} (PubChem title={r['pubchem_title']}).")
            if code == "BUT":
                notes.append(
                    "2022 thesis Appendix A mis-mapped Yelliantty (2022) Table 1 Row 13 'Butylacetate' "
                    "(C6H12O2, n-butyl acetate CID 31272) to PubChem CID 4398339 (Hexanoate, C6H11O2-); "
                    "retained under Appendix A CID 4398339 for historical 87-CID parity."
                )
            elif code == "LRG":
                notes.append(
                    "2022 thesis Appendix A listed stereo-unspecified CID 45027869 (8 unassigned chiral centers); "
                    "refined workflow models canonical (+)-(7S,8R,8'R)-lariciresinol 4-O-beta-D-glucopyranoside "
                    "(CID 11972395, KNFOHFRALRKTOJ-SAOYRWCPSA-N)."
                )
            if all_sim:
                tier = "tentative_ms_similar_to_qualifier_dropped"
            else:
                tier = "tentative_ms_library_match_unauthenticated"

            row_out = {
                "code": code,
                "thesis_name": tname,
                "pubchem_cid": r["pubchem_cid"],
                "thesis_formula": tform,
                "literature_match_status": mstatus,
                "source_paper_table": all_sources,
                "analytical_method": primary["analytical_method"],
                "source_table_row": str(primary["table_row"]),
                "source_reported_name": primary["raw_name"],
                "source_reported_formula": src_form,
                "source_rt_min": str(primary["rt_min"]),
                "source_metric": primary["metric_area_or_mw"],
                "source_had_similar_to_qualifier": all_sim,
                "formula_matches_source_paper": form_match,
                "literature_provenance_tier": tier,
                "audit_notes": " ".join(notes) if notes else "Reported via tentative MS library match without authentic standard confirmation.",
            }
            counts_by_source[primary["source_paper"]] = counts_by_source.get(primary["source_paper"], 0) + 1
        else:
            unmatched.append({"code": code, "thesis_name": tname, "thesis_formula": tform})
            row_out = {
                "code": code,
                "thesis_name": tname,
                "pubchem_cid": r["pubchem_cid"],
                "thesis_formula": tform,
                "literature_match_status": mstatus,
                "source_paper_table": "not_located",
                "analytical_method": "unverified",
                "source_table_row": "",
                "source_reported_name": "",
                "source_reported_formula": "",
                "source_rt_min": "",
                "source_metric": "",
                "source_had_similar_to_qualifier": False,
                "formula_matches_source_paper": False,
                "literature_provenance_tier": "not_located_in_cited_tables",
                "audit_notes": "Not matched directly in Munoz (2021) Table 5 or Yelliantty (2022) Tables 1-2; requires manual check.",
            }
            counts_by_source["not_located"] = counts_by_source.get("not_located", 0) + 1
        out_rows.append(row_out)

    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    tier_counts: dict[str, int] = {}
    for row in out_rows:
        t = row["literature_provenance_tier"]
        tier_counts[t] = tier_counts.get(t, 0) + 1

    focal_codes = ("PRA", "EBC", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "DPR", "LRG", "DBA", "UBS", "ADB", "BUT")
    focal_summary = {r["code"]: r for r in out_rows if r["code"] in focal_codes}

    summary = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "M01b_LiteratureProvenance",
        "primary_source_papers": {
            "munoz_2021": {
                "citation": "Munoz, M. N. M., Alvarado, U. G., Reyes, J. I. L., & Watanabe, K. (2021). Toxicology Reports, 8, 1289-1299.",
                "doi": "10.1016/j.toxrep.2021.06.010",
                "pmcid": "PMC8246092",
                "cached_file": str(MUNOZ_XML.relative_to(ROOT)),
                "sha256": _sha256(MUNOZ_XML),
                "table5_compound_count": len(munoz_rows),
            },
            "yelliantty_2022": {
                "citation": "Yelliantty, Y., Kartasasmita, R. E., Surantaatmadja, S. I., & Rukayadi, Y. (2022). Food Science and Technology, 42.",
                "doi": "10.1590/fst.61320",
                "scielo_pid": "S0101-20612022000100469",
                "cached_file": str(YELL_HTML.relative_to(ROOT)),
                "sha256": _sha256(YELL_HTML),
                "table1_gcms_compound_count": len(y1_rows),
                "table2_hplc_ms_compound_count": len(y2_rows),
            },
        },
        "total_thesis_entries": len(out_rows),
        "matched_non_reference_entries": sum(1 for r in out_rows if r["code"] != "PRA" and r["source_paper_table"] != "not_located"),
        "unmatched_entries_count": len(unmatched),
        "counts_by_primary_source": counts_by_source,
        "counts_by_provenance_tier": tier_counts,
        "similar_to_qualifier_dropped_count": len(similar_to_dropped),
        "similar_to_qualifier_dropped_entries": similar_to_dropped,
        "formula_discrepancy_count": len(formula_discrepancies),
        "formula_discrepancies": formula_discrepancies,
        "unmatched_entries": unmatched,
        "focal_compounds": focal_summary,
        "scientific_interpretation": (
            "Cross-validation against Munoz et al. (2021) and Yelliantty et al. (2022) shows that the 86 thesis compounds "
            "were compiled from putative spectral-library matches (HS-GC-MS, GC-MS NIST/Wiley >=90%, and HPLC-DAD-ESI-MS) "
            "without authentic-standard confirmation. Notably, EBC originates from Yelliantty (2022) Table 2 Peak 27 "
            "(HPLC-DAD-ESI-MS, RT 10.96 min, C20H20O6, tentative MS ID), while multiple thesis entries (e.g., DPR) dropped "
            "the source paper's explicit 'Similar to:' qualifier or carried implausible non-plant MS matches (GLC, EPI, TNP, DBA, UBS)."
        ),
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": _sha256(OUT_CSV),
        },
    }
    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"[M01b] Matched {summary['matched_non_reference_entries']}/86 non-ref entries | "
        f"unmatched={len(unmatched)} | similar_to_dropped={len(similar_to_dropped)} | "
        f"formula_discrepancies={len(formula_discrepancies)}"
    )
    if unmatched:
        print("UNMATCHED:", unmatched)


if __name__ == "__main__":
    main()
