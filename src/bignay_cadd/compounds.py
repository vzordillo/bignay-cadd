"""Appendix A/B thesis extraction, cached PubChem lookup, and RDKit chemical audit."""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


APPENDIX_A_CODE_TO_APPENDIX_B = {"HAD": "HDA"}
APPENDIX_B_CODE_TO_APPENDIX_A = {"HDA": "HAD"}

_CODE_RE = re.compile(r"^[A-Z]{3}$")
_DIGITS_RE = re.compile(r"^\d+$")
_FLOAT_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the target file.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_pypdf(pypdf_dir: Path | None = None):
    import sys

    if pypdf_dir is not None and pypdf_dir.is_dir():
        path_str = str(pypdf_dir)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    import pypdf  # type: ignore

    return pypdf


def _extract_spans(page) -> list[tuple[float, float, str]]:
    spans: list[tuple[float, float, str]] = []

    def _visitor(text: str, cm, tm, font_dict, font_size) -> None:
        cleaned = text.strip()
        if cleaned:
            spans.append((float(tm[4]), float(tm[5]), cleaned))

    page.extract_text(visitor_text=_visitor)
    return spans


def _join_spans_on_line(spans: list[tuple[float, float, str]]) -> str:
    """Reassemble fragments on one line without inserting spurious spaces around hyphens."""
    ordered = sorted(spans, key=lambda s: s[0])
    out = ""
    prev_end_approx: float | None = None
    for x, _, text in ordered:
        if not out:
            out = text
        elif text in {"-", ",", ")", "]", "'", "’"} or out.endswith(("-", "(", "[", "/", "’", "'")):
            out += text
        elif prev_end_approx is not None and x - prev_end_approx < 2.5:
            out += text
        else:
            out += " " + text
        prev_end_approx = x + len(text) * 4.5
    return re.sub(r"\s+", " ", out).strip()


def _join_wrapped_lines(lines: list[str]) -> str:
    out = ""
    for line in lines:
        part = line.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out.endswith(("-", "/")) or part.startswith((",", ")", "]")):
            out += part
        else:
            out += " " + part
    return re.sub(r"\s+", " ", out).strip()


def extract_appendix_a(thesis_pdf: Path, *, pypdf_dir: Path | None = None) -> list[dict[str, Any]]:
    """Extract all 87 compounds from thesis Appendix A (PDF pages 93-110, printed pp. 80-97)."""
    pypdf = _load_pypdf(pypdf_dir)
    reader = pypdf.PdfReader(str(thesis_pdf))
    entries: list[dict[str, Any]] = []

    for pdf_page in range(93, 111):
        printed_page = pdf_page - 13
        spans = _extract_spans(reader.pages[pdf_page - 1])
        # Filter out page numbers and table headers at the top
        body_spans: list[tuple[float, float, str]] = []
        for x, y, text in spans:
            if y > 735.0 and text == str(printed_page):
                continue
            if pdf_page == 93 and y >= 630.0:
                continue
            body_spans.append((x, y, text))

        # Anchor each entry on its 3-letter Code token around x in [165, 200]
        code_anchors = sorted(
            [(x, y, text) for x, y, text in body_spans if 165.0 <= x <= 200.0 and _CODE_RE.match(text)],
            key=lambda s: -s[1],
        )
        if not code_anchors:
            raise ValueError(f"No Appendix A code anchors found on PDF page {pdf_page}")

        buckets: dict[int, list[tuple[float, float, str]]] = {i: [] for i in range(len(code_anchors))}
        for x, y, text in body_spans:
            if 165.0 <= x <= 200.0 and _CODE_RE.match(text):
                continue
            # Assign span to nearest code row vertically; break upward/downward ties cleanly
            nearest = min(range(len(code_anchors)), key=lambda i: abs(y - code_anchors[i][1]))
            buckets[nearest].append((x, y, text))

        for idx, (_, code_y, code) in enumerate(code_anchors):
            row_spans = buckets[idx]
            cid_spans = sorted(
                [(y, text) for x, y, text in row_spans if x < 165.0 and _DIGITS_RE.match(text)],
                key=lambda z: -z[0],
            )
            if not cid_spans:
                raise ValueError(f"Missing CID for code {code} on PDF page {pdf_page}")
            cid = int("".join(text for _, text in cid_spans))

            name_spans = [(x, y, text) for x, y, text in row_spans if x >= 200.0]
            # Group name spans by y (tolerance 3.0 pt)
            lines_by_y: list[tuple[float, list[tuple[float, float, str]]]] = []
            for sp in sorted(name_spans, key=lambda z: (-z[1], z[0])):
                if lines_by_y and abs(sp[1] - lines_by_y[-1][0]) <= 3.0:
                    lines_by_y[-1][1].append(sp)
                else:
                    lines_by_y.append((sp[1], [sp]))
            lines = [_join_spans_on_line(group) for _, group in lines_by_y]
            source_name = _join_wrapped_lines(lines)
            if not source_name:
                raise ValueError(f"Empty compound name for {code} (CID {cid}) on PDF page {pdf_page}")

            entries.append(
                {
                    "code": code,
                    "appendix_b_code": APPENDIX_A_CODE_TO_APPENDIX_B.get(code, code),
                    "pubchem_cid": cid,
                    "source_name": source_name,
                    "appendix_a_pdf_page": pdf_page,
                    "appendix_a_printed_page": printed_page,
                }
            )

    if len(entries) != 87:
        raise AssertionError(f"Expected 87 Appendix A entries, extracted {len(entries)}")
    codes = [e["code"] for e in entries]
    if len(set(codes)) != 87:
        raise AssertionError("Duplicate Appendix A codes encountered.")
    return entries


def _compute_average_ranks(scores: list[float]) -> list[float]:
    """Compute 1-based ascending ranks with average tie handling (most negative score -> rank 1)."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and scores[order[end]] == scores[order[idx]]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for k in range(idx, end):
            ranks[order[k]] = avg_rank
        idx = end
    return ranks


def extract_appendix_b(thesis_pdf: Path, *, pypdf_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract all 87 Appendix B rows (PDF pages 111-113, printed pp. 98-100) and verify arithmetic."""
    pypdf = _load_pypdf(pypdf_dir)
    reader = pypdf.PdfReader(str(thesis_pdf))
    rows: list[dict[str, Any]] = []

    # Approximate x-column centers on letter page (PDF 111-113):
    # code ~116, ad4_e ~167-190, ad4_r ~225, vina_e ~272-290, vina_r ~327, cons ~374-395, rank_sum ~443, rmsd ~502
    col_bounds = [
        ("code", 95.0, 150.0),
        ("ad4_score", 150.0, 210.0),
        ("ad4_rank", 210.0, 255.0),
        ("vina_score", 255.0, 310.0),
        ("vina_rank", 310.0, 355.0),
        ("consensus_score", 355.0, 425.0),
        ("rank_sum", 425.0, 480.0),
        ("inter_engine_rmsd", 480.0, 560.0),
    ]

    for pdf_page in range(111, 114):
        printed_page = pdf_page - 13
        spans = _extract_spans(reader.pages[pdf_page - 1])
        # Group into horizontal table lines by y (tolerance 3.0 pt)
        grouped: list[tuple[float, list[tuple[float, float, str]]]] = []
        for x, y, text in sorted(spans, key=lambda s: (-s[1], s[0])):
            if y > 735.0 and text == str(printed_page):
                continue
            if grouped and abs(y - grouped[-1][0]) <= 3.0:
                grouped[-1][1].append((x, y, text))
            else:
                grouped.append((y, [(x, y, text)]))

        for y, line_spans in grouped:
            if y >= 625.0 and pdf_page == 111:
                continue  # skip Appendix B header rows
            cols: dict[str, str] = {}
            for col_name, lo, hi in col_bounds:
                parts = [t for x, _, t in sorted(line_spans, key=lambda s: s[0]) if lo <= x < hi]
                if parts:
                    cols[col_name] = "".join(parts)
            if "code" not in cols or not _CODE_RE.match(cols["code"]):
                continue
            expected_keys = {name for name, _, _ in col_bounds}
            if set(cols) != expected_keys:
                raise ValueError(f"Missing Appendix B columns on PDF page {pdf_page} near {cols}: got {sorted(cols)}")
            for num_col in expected_keys - {"code"}:
                if not _FLOAT_RE.match(cols[num_col]):
                    raise ValueError(f"Non-numeric column {num_col}={cols[num_col]!r} for {cols['code']}")

            ad4_e = float(cols["ad4_score"])
            ad4_r = float(cols["ad4_rank"])
            vina_e = float(cols["vina_score"])
            vina_r = float(cols["vina_rank"])
            cons = float(cols["consensus_score"])
            rsum = float(cols["rank_sum"])
            rmsd = float(cols["inter_engine_rmsd"])

            rows.append(
                {
                    "appendix_b_code": cols["code"],
                    "appendix_a_code": APPENDIX_B_CODE_TO_APPENDIX_A.get(cols["code"], cols["code"]),
                    "historical_ad4_kcal_mol": ad4_e,
                    "historical_ad4_rank_thesis": ad4_r,
                    "historical_vina_kcal_mol": vina_e,
                    "historical_vina_rank_thesis": vina_r,
                    "historical_consensus_score_thesis": cons,
                    "historical_rank_sum_thesis": rsum,
                    "historical_reported_rmsd_angstrom": rmsd,
                    "appendix_b_pdf_page": pdf_page,
                    "appendix_b_printed_page": printed_page,
                }
            )

    if len(rows) != 87:
        raise AssertionError(f"Expected 87 Appendix B rows, extracted {len(rows)}")
    b_codes = [r["appendix_b_code"] for r in rows]
    if len(set(b_codes)) != 87:
        raise AssertionError("Duplicate Appendix B codes encountered.")

    # Verify arithmetic invariants across all 87 rows
    recomp_ad4_ranks = _compute_average_ranks([r["historical_ad4_kcal_mol"] for r in rows])
    recomp_vina_ranks = _compute_average_ranks([r["historical_vina_kcal_mol"] for r in rows])

    rank_discrepancies: list[dict[str, Any]] = []
    positive_vina_entries: list[dict[str, Any]] = []
    for row, r_ad4, r_vina in zip(rows, recomp_ad4_ranks, recomp_vina_ranks):
        row["recomputed_ad4_rank"] = r_ad4
        row["recomputed_vina_rank"] = r_vina
        row["recomputed_rank_sum"] = r_ad4 + r_vina
        mean_score = (row["historical_ad4_kcal_mol"] + row["historical_vina_kcal_mol"]) / 2.0
        row["recomputed_mean_score_kcal_mol"] = round(mean_score, 4)

        if abs((row["historical_ad4_rank_thesis"] + row["historical_vina_rank_thesis"]) - row["historical_rank_sum_thesis"]) > 1e-6:
            raise AssertionError(f"Rank sum mismatch in Appendix B for {row['appendix_b_code']}: {row}")
        if abs(mean_score - row["historical_consensus_score_thesis"]) > 0.015:
            raise AssertionError(f"Consensus mean mismatch in Appendix B for {row['appendix_b_code']}: {row}")

        if abs(r_ad4 - row["historical_ad4_rank_thesis"]) > 1e-6 or abs(r_vina - row["historical_vina_rank_thesis"]) > 1e-6:
            rank_discrepancies.append(
                {
                    "code": row["appendix_b_code"],
                    "thesis_ad4_rank": row["historical_ad4_rank_thesis"],
                    "recomputed_ad4_rank": r_ad4,
                    "thesis_vina_rank": row["historical_vina_rank_thesis"],
                    "recomputed_vina_rank": r_vina,
                }
            )
        if row["historical_vina_kcal_mol"] > 0.0:
            positive_vina_entries.append(
                {
                    "code": row["appendix_b_code"],
                    "historical_vina_kcal_mol": row["historical_vina_kcal_mol"],
                    "historical_ad4_kcal_mol": row["historical_ad4_kcal_mol"],
                    "historical_consensus_score_thesis": row["historical_consensus_score_thesis"],
                }
            )

    summary = {
        "row_count": len(rows),
        "code_mismatch_had_vs_hda": True,
        "all_rank_sums_exact": True,
        "all_consensus_means_within_0_015": True,
        "rank_tie_discrepancy_count": len(rank_discrepancies),
        "rank_tie_discrepancies": rank_discrepancies,
        "positive_vina_entries": positive_vina_entries,
    }
    return rows, summary


def fetch_pubchem_properties(
    cids: list[int],
    cache_json: Path,
    manifest_json: Path,
    *,
    batch_size: int = 25,
    delay_seconds: float = 0.5,
    max_retries: int = 4,
    repo_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch PubChem PUG REST properties in polite batches and cache raw responses + provenance."""
    if cache_json.exists() and manifest_json.exists():
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        return cached["PropertyTable"]["Properties"], manifest
    if cache_json.exists() or manifest_json.exists():
        raise FileExistsError("Only one of PubChem cache or manifest exists; refusing partial overwrite.")

    unique_cids = sorted(set(cids))
    all_props: list[dict[str, Any]] = []
    batch_records: list[dict[str, Any]] = []
    fields = "Title,MolecularFormula,MolecularWeight,SMILES,ConnectivitySMILES,InChIKey,IUPACName"

    for start in range(0, len(unique_cids), batch_size):
        batch = unique_cids[start : start + batch_size]
        cid_csv = ",".join(str(c) for c in batch)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_csv}/property/{fields}/JSON"
        req = Request(url, headers={"User-Agent": "bignay-cadd/0.1 (reproducible-research)"})

        last_err: Exception | None = None
        payload: dict[str, Any] | None = None
        http_status: int | None = None
        for attempt in range(1, max_retries + 1):
            try:
                with urlopen(req, timeout=30) as resp:
                    http_status = int(resp.status)
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (HTTPError, URLError, TimeoutError) as exc:
                last_err = exc
                status_code = getattr(exc, "code", None)
                if status_code not in (None, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"Non-retryable PubChem error {status_code} for URL {url}: {exc}") from exc
                time.sleep(delay_seconds * (2 ** (attempt - 1)))

        if payload is None or "PropertyTable" not in payload or "Properties" not in payload["PropertyTable"]:
            raise RuntimeError(f"Failed PubChem fetch for batch {batch}: {last_err}")

        props = payload["PropertyTable"]["Properties"]
        returned_cids = {int(p["CID"]) for p in props}
        missing = sorted(set(batch) - returned_cids)
        if missing:
            raise ValueError(f"PubChem omitted CIDs in batch response: {missing}")

        all_props.extend(props)
        batch_records.append(
            {
                "url": url,
                "cids_requested": batch,
                "http_status": http_status,
                "returned_count": len(props),
                "retrieved_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
            }
        )
        if start + batch_size < len(unique_cids):
            time.sleep(delay_seconds)

    by_cid = {int(p["CID"]): p for p in all_props}
    missing_total = sorted(set(cids) - set(by_cid))
    if missing_total:
        raise ValueError(f"Missing PubChem records for CIDs: {missing_total}")

    raw_doc = {
        "PropertyTable": {
            "Properties": [by_cid[c] for c in sorted(by_cid)],
        }
    }
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    with cache_json.open("x", encoding="utf-8") as handle:
        json.dump(raw_doc, handle, indent=2)
        handle.write("\n")

    manifest = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "requested_cid_count": len(unique_cids),
        "returned_record_count": len(by_cid),
        "fields_requested": fields.split(","),
        "response_keys_observed": sorted({k for row in by_cid.values() for k in row}),
        "cache_file": str(cache_json.resolve().relative_to(repo_root.resolve())),
        "cache_sha256": sha256_file(cache_json),
        "batches": batch_records,
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with manifest_json.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    return raw_doc["PropertyTable"]["Properties"], manifest


def _tokenize_name(name: str) -> set[str]:
    norm = name.lower()
    norm = norm.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    tokens = {
        t
        for t in re.split(r"[^a-z0-9]+", norm)
        if len(t) >= 3 and t not in {"acid", "ester", "ethyl", "methyl"}
    }
    return tokens


def audit_compound_library(
    appendix_a: list[dict[str, Any]],
    appendix_b: list[dict[str, Any]],
    appendix_b_summary: dict[str, Any],
    pubchem_properties: list[dict[str, Any]],
    pubchem_manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run RDKit chemical, stereochemical, ionization, and CID-name audit across all 87 entries.

    Args:
        appendix_a: Extracted Appendix A compound records.
        appendix_b: Extracted Appendix B historical docking records.
        appendix_b_summary: Verification summary for Appendix B rank/score parity.
        pubchem_properties: Cached PubChem property rows keyed by CID.
        pubchem_manifest: Provenance manifest for the cached PubChem properties.

    Returns:
        Tuple of `(library_rows, appendix_b_rows, audit_summary)`.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    a_codes = {row["code"] for row in appendix_a}
    b_mapped_a_codes = {row["appendix_a_code"] for row in appendix_b}
    if a_codes != b_mapped_a_codes:
        raise AssertionError(
            f"Appendix A and B code mismatch: A-B={sorted(a_codes - b_mapped_a_codes)}, B-A={sorted(b_mapped_a_codes - a_codes)}"
        )

    b_by_a_code = {row["appendix_a_code"]: row for row in appendix_b}
    pub_by_cid = {int(row["CID"]): row for row in pubchem_properties}

    smarts_patterns = {
        "sulfonic_acid": Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[OX2H1]"),
        "sulfate_monoester": Chem.MolFromSmarts("[#6][OX2][SX4](=[OX1])(=[OX1])[OX2H1]"),
        "phosphoric_acid_or_diester_oh": Chem.MolFromSmarts("[PX4](=[OX1])[OX2H1]"),
        "carboxylic_acid": Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]"),
        "tetrazole_nh": Chem.MolFromSmarts("[$(c1[nH]nnn1),$(c1n[nH]nn1)]"),
        "aliphatic_amine": Chem.MolFromSmarts(
            "[NX3;H2,H1,H0;!$(NC=O);!$(N=*);!$([N+](=O)[O-]);!$(N-[NX2]=[OX1]);!$(N~[a])]"
        ),
        "aniline_nh": Chem.MolFromSmarts("[NX3;H2,H1][c]"),
        "phenol_oh": Chem.MolFromSmarts("[OX2H1][c]"),
    }
    if any(p is None for p in smarts_patterns.values()):
        raise AssertionError("Failed to compile ionizable SMARTS pattern.")

    # Track duplicates across the 87 entries
    cid_counts: dict[int, int] = {}
    for row in appendix_a:
        cid_counts[row["pubchem_cid"]] = cid_counts.get(row["pubchem_cid"], 0) + 1

    inchikey_counts: dict[str, int] = {}
    conn_counts: dict[str, int] = {}
    for row in appendix_a:
        ik = pub_by_cid[row["pubchem_cid"]]["InChIKey"]
        inchikey_counts[ik] = inchikey_counts.get(ik, 0) + 1
        conn = ik.split("-")[0]
        conn_counts[conn] = conn_counts.get(conn, 0) + 1

    library_rows: list[dict[str, Any]] = []
    cid_name_mismatches: list[dict[str, Any]] = []
    multi_fragment_entries: list[dict[str, Any]] = []
    nonzero_charge_entries: list[dict[str, Any]] = []
    unusual_element_entries: list[dict[str, Any]] = []
    mmff94_missing_entries: list[dict[str, Any]] = []
    unassigned_chiral_entries: list[dict[str, Any]] = []
    unassigned_double_bond_entries: list[dict[str, Any]] = []
    ionizable_at_ph7_4_candidates: list[dict[str, Any]] = []
    phenol_only_candidates: list[dict[str, Any]] = []
    duplicate_entries: list[dict[str, Any]] = []

    for a_row in appendix_a:
        code = a_row["code"]
        cid = int(a_row["pubchem_cid"])
        b_row = b_by_a_code[code]
        pub = pub_by_cid[cid]
        smiles = pub.get("SMILES") or pub.get("IsomericSMILES") or pub.get("ConnectivitySMILES")
        if not smiles:
            raise ValueError(f"No SMILES field in PubChem record for CID {cid}")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit failed to parse PubChem SMILES for {code} (CID {cid}): {smiles}")
        calc_formula = rdMolDescriptors.CalcMolFormula(mol)
        calc_inchikey = Chem.MolToInchiKey(mol)
        if calc_formula != pub["MolecularFormula"]:
            raise ValueError(f"Formula mismatch for {code} (CID {cid}): {calc_formula} != {pub['MolecularFormula']}")
        if calc_inchikey != pub["InChIKey"]:
            raise ValueError(f"InChIKey mismatch for {code} (CID {cid}): {calc_inchikey} != {pub['InChIKey']}")

        formal_charge = int(Chem.GetFormalCharge(mol))
        fragments = len(Chem.GetMolFrags(mol))
        heavy_atoms = int(mol.GetNumHeavyAtoms())
        rotatable_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        elements = sorted({atom.GetSymbol() for atom in mol.GetAtoms()})
        unusual_elements = sorted(set(elements) - {"C", "H", "N", "O", "S"})

        chiral_info = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        assigned_chiral = sum(1 for _, label in chiral_info if label != "?")
        unassigned_chiral = sum(1 for _, label in chiral_info if label == "?")

        stereo_items = Chem.FindPotentialStereo(mol)
        unassigned_db = sum(
            1
            for si in stereo_items
            if si.type == Chem.StereoType.Bond_Double and si.specified == Chem.StereoSpecified.Unspecified
        )

        mol_h = Chem.AddHs(mol)
        has_mmff94 = bool(AllChem.MMFFHasAllMoleculeParams(mol_h))

        groups_detected = sorted(
            name for name, pat in smarts_patterns.items() if mol.HasSubstructMatch(pat)
        )
        if formal_charge != 0:
            groups_detected = sorted([*groups_detected, f"pre_charged_{formal_charge:+d}"])
        # Note zwitterion/charged state already ionizable or protonatable groups
        ionizable_ph7_4_groups = [g for g in groups_detected if g not in {"phenol_oh", "aniline_nh"}]

        pub_title = pub.get("Title", "")
        pub_iupac = pub.get("IUPACName", "")
        src_tokens = _tokenize_name(a_row["source_name"])
        pub_tokens = _tokenize_name(pub_title) | _tokenize_name(pub_iupac)
        token_overlap = sorted(src_tokens & pub_tokens)
        cid_name_match_flag = (
            "matched_token"
            if (token_overlap or a_row["source_name"].lower() == pub_title.lower())
            else "review_name_vs_cid"
        )

        ik = pub["InChIKey"]
        conn = ik.split("-")[0]
        dup_cid = cid_counts[cid] > 1
        dup_ik = inchikey_counts[ik] > 1
        dup_conn = conn_counts[conn] > 1

        if cid_name_match_flag != "matched_token":
            cid_name_mismatches.append(
                {
                    "code": code,
                    "pubchem_cid": cid,
                    "source_name": a_row["source_name"],
                    "pubchem_title": pub_title,
                    "pubchem_iupac": pub_iupac,
                    "smiles": smiles,
                }
            )
        if fragments != 1:
            multi_fragment_entries.append({"code": code, "cid": cid, "source_name": a_row["source_name"], "fragments": fragments})
        if formal_charge != 0:
            nonzero_charge_entries.append({"code": code, "cid": cid, "source_name": a_row["source_name"], "formal_charge": formal_charge})
        if unusual_elements:
            unusual_element_entries.append(
                {"code": code, "cid": cid, "source_name": a_row["source_name"], "unusual_elements": unusual_elements}
            )
        if not has_mmff94:
            mmff94_missing_entries.append({"code": code, "cid": cid, "source_name": a_row["source_name"], "elements": elements})
        if unassigned_chiral > 0:
            unassigned_chiral_entries.append(
                {
                    "code": code,
                    "cid": cid,
                    "source_name": a_row["source_name"],
                    "unassigned_tetrahedral_centers": unassigned_chiral,
                    "assigned_chiral": assigned_chiral,
                }
            )
        if unassigned_db > 0:
            unassigned_double_bond_entries.append(
                {
                    "code": code,
                    "cid": cid,
                    "source_name": a_row["source_name"],
                    "unassigned_double_bonds": unassigned_db,
                }
            )
        if ionizable_ph7_4_groups:
            ionizable_at_ph7_4_candidates.append(
                {
                    "code": code,
                    "cid": cid,
                    "source_name": a_row["source_name"],
                    "groups": ionizable_ph7_4_groups,
                    "all_groups": groups_detected,
                    "smiles": smiles,
                }
            )
        elif "phenol_oh" in groups_detected or "aniline_nh" in groups_detected:
            phenol_only_candidates.append(
                {
                    "code": code,
                    "cid": cid,
                    "source_name": a_row["source_name"],
                    "groups": groups_detected,
                }
            )
        if dup_cid or dup_ik or dup_conn:
            duplicate_entries.append(
                {
                    "code": code,
                    "cid": cid,
                    "source_name": a_row["source_name"],
                    "inchikey": ik,
                    "duplicate_cid": dup_cid,
                    "duplicate_inchikey": dup_ik,
                    "duplicate_connectivity_block": dup_conn,
                }
            )

        identity_note = (
            "PubChem CID structure verified; primary literature and "
            "plant natural-product occurrence audited separately"
        )
        if code == "BUT":
            identity_note = (
                "2022 thesis Appendix A mis-mapped Yelliantty (2022) Table 1 Row 13 'Butylacetate' "
                "(C6H12O2, n-butyl acetate CID 31272) to PubChem CID 4398339 (Hexanoate, C6H11O2-); "
                "retained under Appendix A CID 4398339 for historical 87-CID parity and flagged"
            )
        elif code == "LRG":
            identity_note = (
                "2022 thesis Appendix A listed flat CID 45027869 (8 unassigned chiral centers); "
                "upgraded in refined pH 7.4 workflow to canonical (+)-(7S,8R,8'R)-lariciresinol "
                "4-O-beta-D-glucopyranoside (CID 11972395, KNFOHFRALRKTOJ-SAOYRWCPSA-N)"
            )
        elif unassigned_chiral > 0 or unassigned_db > 0:
            identity_note = (
                f"Appendix A PubChem CID {cid} has {unassigned_chiral} unassigned chiral center(s) "
                f"and {unassigned_db} unassigned double bond(s); single ETKDGv3 conformer/isomer sampled"
            )

        library_rows.append(
            {
                "code": code,
                "appendix_b_code": b_row["appendix_b_code"],
                "source_name": a_row["source_name"],
                "pubchem_cid": cid,
                "pubchem_title": pub_title,
                "pubchem_iupac_name": pub_iupac,
                "appendix_a_pdf_page": a_row["appendix_a_pdf_page"],
                "appendix_a_printed_page": a_row["appendix_a_printed_page"],
                "formula": pub["MolecularFormula"],
                "mw_pubchem_da": pub["MolecularWeight"],
                "smiles": smiles,
                "inchikey": ik,
                "formal_charge": formal_charge,
                "fragments": fragments,
                "heavy_atoms": heavy_atoms,
                "rotatable_bonds": rotatable_bonds,
                "elements": ";".join(elements),
                "unusual_elements": ";".join(unusual_elements),
                "assigned_tetrahedral_centers": assigned_chiral,
                "unassigned_tetrahedral_centers": unassigned_chiral,
                "unassigned_double_bonds": unassigned_db,
                "has_mmff94_params": has_mmff94,
                "ionizable_groups_detected": ";".join(groups_detected),
                "ionizable_ph7_4_likely": bool(ionizable_ph7_4_groups),
                "duplicate_cid": dup_cid,
                "duplicate_inchikey": dup_ik,
                "duplicate_connectivity_block": dup_conn,
                "cid_name_match_flag": cid_name_match_flag,
                "historical_ad4_kcal_mol": b_row["historical_ad4_kcal_mol"],
                "historical_vina_kcal_mol": b_row["historical_vina_kcal_mol"],
                "historical_consensus_score_thesis": b_row["historical_consensus_score_thesis"],
                "historical_rank_sum_thesis": b_row["historical_rank_sum_thesis"],
                "historical_reported_rmsd_angstrom": b_row["historical_reported_rmsd_angstrom"],
                "identity_status": identity_note,
            }
        )

    audit = {
        "schema_version": 2,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "total_entries": len(library_rows),
        "pubchem_manifest_cache_sha256": pubchem_manifest["cache_sha256"],
        "appendix_b_verification": appendix_b_summary,
        "counts": {
            "rdkit_parse_failures": 0,
            "multi_fragment_entries": len(multi_fragment_entries),
            "nonzero_formal_charge_entries": len(nonzero_charge_entries),
            "unusual_element_entries": len(unusual_element_entries),
            "mmff94_missing_params_entries": len(mmff94_missing_entries),
            "unassigned_tetrahedral_center_entries": len(unassigned_chiral_entries),
            "unassigned_double_bond_entries": len(unassigned_double_bond_entries),
            "ionizable_ph7_4_likely_entries": len(ionizable_at_ph7_4_candidates),
            "phenol_or_aniline_only_entries": len(phenol_only_candidates),
            "cid_name_review_entries": len(cid_name_mismatches),
            "duplicate_or_stereoisomer_entries": len(duplicate_entries),
        },
        "anomalies": {
            "cid_name_mismatches": cid_name_mismatches,
            "thesis_cid_structure_misassignments": [
                {
                    "code": "BUT",
                    "appendix_a_pubchem_cid": 4398339,
                    "appendix_a_pubchem_title": "Hexanoate",
                    "source_name": "Butylacetate",
                    "primary_paper_report": "Yelliantty (2022) Table 1 Row 13 GC-MS reported 'Butylacetate' (C6H12O2, RT 15.908 min; canonical n-butyl acetate is CID 31272)",
                    "resolution_policy": (
                        "Retained Appendix A CID 4398339 (Hexanoate, -1) in the 111-state cohort to preserve "
                        "exact 87-entry historical Appendix A/B CID traceability (AD4 -7.77 kcal/mol, consensus rank #79) "
                        "while explicitly flagging the thesis CID misassignment."
                    ),
                }
            ],
            "curated_stereoisomer_upgrades": [
                {
                    "code": "LRG",
                    "appendix_a_pubchem_cid": 45027869,
                    "refined_modeled_pubchem_cid": 11972395,
                    "refined_modeled_inchikey": "KNFOHFRALRKTOJ-SAOYRWCPSA-N",
                    "refined_modeled_name": "(+)-(7S,8R,8'R)-Lariciresinol 4-O-beta-D-glucopyranoside",
                    "resolution_policy": (
                        "Appendix A listed flat CID 45027869 (8 unassigned tetrahedral stereocenters); "
                        "upgraded in ligand preparation and screening to canonical higher-plant "
                        "(+)-lariciresinol 4-O-beta-D-glucopyranoside (CID 11972395, 0 unassigned centers)."
                    ),
                }
            ],
            "multi_fragment_entries": multi_fragment_entries,
            "nonzero_charge_entries": nonzero_charge_entries,
            "unusual_element_entries": unusual_element_entries,
            "mmff94_missing_params_entries": mmff94_missing_entries,
            "unassigned_tetrahedral_center_entries": unassigned_chiral_entries,
            "unassigned_double_bond_entries": unassigned_double_bond_entries,
            "ionizable_at_ph7_4_candidates": ionizable_at_ph7_4_candidates,
            "phenol_or_aniline_only_candidates": phenol_only_candidates,
            "duplicate_entries": duplicate_entries,
        },
    }
    return library_rows, appendix_b, audit
