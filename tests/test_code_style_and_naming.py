"""Enforcement tests for Google Python Style Guide, systematic snake_case naming, and zero legacy heuristics."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
from typing import Any
import unittest

ROOT = Path(__file__).resolve().parents[1]

SNAKE_CASE_FILE_RE = re.compile(r"^[a-z0-9_]+\.(py|csv|json|md)$")
LEGACY_HEURISTIC_TOKENS = (
    "_classify_provenance",
    "provenance_category_flag",
    "synthetic_dye_surfactant_or_reagent_suspect",
    "mammalian_steroid_bile_or_prostaglandin_suspect",
    "phytochemical_candidates",
    "refined_phytochemical_rank",
)
INTERNAL_STAGE_RE = re.compile(r"\b(M0[1-9][a-c]?|Stage\s+[12])\b")


def _active_python_files() -> list[Path]:
    """Return all non-archived Python modules across `src/`, `scripts/`, and `tests/`."""
    files: list[Path] = []
    files.extend(sorted((ROOT / "src" / "bignay_cadd").glob("*.py")))
    for sub in ("curation", "preparation", "validation", "screening", "analysis", "supplementary"):
        files.extend(sorted((ROOT / "scripts" / sub).glob("*.py")))
    files.extend(sorted((ROOT / "tests").glob("test_*.py")))
    return files


class CodeStyleAndSystematicNamingTests(unittest.TestCase):
    """Enforce Google Python Style AST rules, snake_case file naming, and clean presentation."""

    def test_google_style_ast_docstrings_exceptions_and_defaults(self) -> None:
        """Verify module/public docstrings, zero bare `except:`, and zero mutable default arguments."""
        mutable_nodes = (ast.List, ast.Dict, ast.Set, ast.Call)
        allowed_call_defaults = {"Path"}
        violations: list[str] = []

        for py_path in _active_python_files():
            rel = py_path.relative_to(ROOT)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

            if py_path.name != "__init__.py" and not ast.get_docstring(tree):
                violations.append(f"{rel}: missing module docstring")

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                    if not ast.get_docstring(node):
                        violations.append(f"{rel}:{node.lineno}: public function `{node.name}` missing docstring")
                elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    if not ast.get_docstring(node):
                        violations.append(f"{rel}:{node.lineno}: public class `{node.name}` missing docstring")
                    for subnode in node.body:
                        if isinstance(subnode, (ast.FunctionDef, ast.AsyncFunctionDef)) and not subnode.name.startswith("_"):
                            if not ast.get_docstring(subnode):
                                violations.append(
                                    f"{rel}:{subnode.lineno}: public method `{node.name}.{subnode.name}` missing docstring"
                                )

            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    violations.append(f"{rel}:{node.lineno}: bare `except:` handler")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
                    for default_expr in defaults:
                        if isinstance(default_expr, ast.Call):
                            func_name = ""
                            if isinstance(default_expr.func, ast.Name):
                                func_name = default_expr.func.id
                            elif isinstance(default_expr.func, ast.Attribute):
                                func_name = default_expr.func.attr
                            if func_name in allowed_call_defaults:
                                continue
                        if isinstance(default_expr, mutable_nodes):
                            violations.append(
                                f"{rel}:{node.lineno}: mutable or call default argument in `{node.name}`"
                            )

        self.assertEqual(violations, [], "Google Python Style AST violations:\n" + "\n".join(violations))

    def test_systematic_snake_case_naming_across_records_and_scripts(self) -> None:
        """Verify active files in `records/` and `scripts/` follow systematic `snake_case` naming."""
        bad_names: list[str] = []

        for top_file in (ROOT / "records" / "bignay_87_results.csv", ROOT / "records" / "bignay_87_results.json"):
            self.assertTrue(top_file.is_file(), f"Missing canonical master record: {top_file}")
            if not SNAKE_CASE_FILE_RE.match(top_file.name):
                bad_names.append(str(top_file.relative_to(ROOT)))

        for rec_sub in ("curation", "validation", "screening"):
            for p in sorted((ROOT / "records" / rec_sub).iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    if not SNAKE_CASE_FILE_RE.match(p.name):
                        bad_names.append(str(p.relative_to(ROOT)))

        for scr_sub in ("curation", "preparation", "validation", "screening", "analysis", "supplementary"):
            for p in sorted((ROOT / "scripts" / scr_sub).iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    if not SNAKE_CASE_FILE_RE.match(p.name):
                        bad_names.append(str(p.relative_to(ROOT)))

        for reserved_dir in (
            ROOT / "scripts" / "md",
            ROOT / "scripts" / "free_energy",
            ROOT / "records" / "md",
            ROOT / "records" / "free_energy",
            ROOT / "outputs" / "md",
            ROOT / "outputs" / "free_energy",
        ):
            self.assertTrue(reserved_dir.is_dir(), f"Missing reserved phase directory: {reserved_dir}")

        self.assertEqual(bad_names, [], f"Non-snake_case filenames found: {bad_names}")

    def test_zero_legacy_keyword_heuristics_in_active_code_docs_and_records(self) -> None:
        """Verify deprecated keyword-heuristic tokens are completely absent from active code and records."""
        targets: list[Path] = [
            ROOT / "README.md",
            ROOT / "outputs" / "figures" / "supplementary" / "README.md",
            ROOT / "records" / "bignay_87_results.csv",
            ROOT / "records" / "bignay_87_results.json",
        ]
        targets.extend(sorted((ROOT / "src" / "bignay_cadd").glob("*.py")))
        for sub in ("curation", "preparation", "validation", "screening", "analysis", "supplementary"):
            targets.extend(sorted((ROOT / "scripts" / sub).glob("*.py")))
        targets.extend(sorted((ROOT / "notebooks").glob("0[1-9]_*.py")))
        for sub in ("curation", "validation", "screening"):
            targets.extend(p for p in sorted((ROOT / "records" / sub).iterdir()) if p.is_file())

        hits: list[str] = []
        for path in targets:
            txt = path.read_text(encoding="utf-8")
            for tok in LEGACY_HEURISTIC_TOKENS:
                if tok in txt:
                    hits.append(f"{path.relative_to(ROOT)}: contains `{tok}`")

        self.assertEqual(hits, [], "Legacy heuristic tokens found:\n" + "\n".join(hits))

    def test_unified_presentation_free_of_internal_milestone_labels(self) -> None:
        """Verify README, supplementary gallery README, and notebooks 01-09 have zero M01-M09 or Stage 1/2 tags."""
        presentation_files: list[Path] = [
            ROOT / "README.md",
            ROOT / "outputs" / "figures" / "supplementary" / "README.md",
        ]
        presentation_files.extend(sorted((ROOT / "notebooks").glob("0[1-9]_*.py")))

        hits: list[str] = []
        for path in presentation_files:
            txt = path.read_text(encoding="utf-8")
            found = sorted(set(INTERNAL_STAGE_RE.findall(txt)))
            if found:
                hits.append(f"{path.relative_to(ROOT)}: {found}")

        self.assertEqual(hits, [], "Internal milestone/stage labels found in presentation:\n" + "\n".join(hits))

    def test_all_active_script_default_paths_exist_on_disk(self) -> None:
        """Verify all AST-resolved default Path constants and CLI defaults in active `scripts/` exist on disk."""

        def _eval_path(node: ast.AST, env: dict[str, Path]) -> Path | str | None:
            if isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    return ROOT / node.args[0].value
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                left = _eval_path(node.left, env)
                right = _eval_path(node.right, env)
                if isinstance(left, Path) and isinstance(right, (str, Path)):
                    return left / right
            return None

        missing: list[str] = []
        resolved_count = 0
        for sub in ("curation", "preparation", "validation", "screening", "analysis", "supplementary"):
            for py_path in sorted((ROOT / "scripts" / sub).glob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                env: dict[str, Path] = {"ROOT": ROOT, "REPO": ROOT, "REPO_ROOT": ROOT}
                candidates: list[tuple[int, str, Path]] = []

                for stmt in ast.walk(tree):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        val: Any = _eval_path(stmt.value, env)
                        if isinstance(val, Path):
                            env[stmt.targets[0].id] = val
                            candidates.append((stmt.lineno, stmt.targets[0].id, val))
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                        val = _eval_path(stmt.value, env)
                        if isinstance(val, Path):
                            env[stmt.target.id] = val
                            candidates.append((stmt.lineno, stmt.target.id, val))
                    elif (
                        isinstance(stmt, ast.Call)
                        and isinstance(stmt.func, ast.Attribute)
                        and stmt.func.attr == "add_argument"
                    ):
                        flag = stmt.args[0].value if stmt.args and isinstance(stmt.args[0], ast.Constant) else "arg"
                        for kw in stmt.keywords:
                            if kw.arg == "default":
                                val = _eval_path(kw.value, env)
                                if isinstance(val, Path):
                                    candidates.append((stmt.lineno, str(flag), val))

                for lineno, label, path_obj in candidates:
                    resolved_count += 1
                    maps_fld = path_obj.with_name(path_obj.name + ".maps.fld")
                    rel_parts = path_obj.relative_to(ROOT).parts
                    is_gitignored_scope = (
                        "archive" in rel_parts
                        or "pymol_panels" in rel_parts
                        or (len(rel_parts) >= 1 and rel_parts[0] == "tools")
                        or rel_parts[:2] == ("outputs", "thesis_extraction")
                    )
                    if is_gitignored_scope and not (os.path.lexists(path_obj) or os.path.lexists(maps_fld)):
                        continue
                    if not (os.path.lexists(path_obj) or os.path.lexists(maps_fld)):
                        missing.append(
                            f"{py_path.relative_to(ROOT)}:{lineno} ({label}) -> {path_obj.relative_to(ROOT)}"
                        )

        self.assertGreaterEqual(resolved_count, 150)
        self.assertEqual(missing, [], "Missing default paths in active scripts:\n" + "\n".join(missing))


if __name__ == "__main__":
    unittest.main()
