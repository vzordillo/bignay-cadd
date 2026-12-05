"""Multi-objective non-dominated Pareto layer assignment for candidate triage."""

from __future__ import annotations

import math
from typing import Any, Sequence


PARETO_OBJECTIVES: tuple[tuple[str, str], ...] = (
    ("consensus_mean_rank", "min"),
    ("knt_tanimoto_vina", "max"),
    ("posebusters_pass_count", "max"),
    ("qed", "max"),
)

LEGACY_VINA_PARETO_OBJECTIVES: tuple[tuple[str, str], ...] = (
    ("median_top1_score_kcal_mol", "min"),
    ("consensus_tanimoto_all_vs_knt", "max"),
    ("top1_cluster1_occupancy", "max"),
    ("qed", "max"),
)


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() == "true"


def _dominates(vec_b: tuple[float, ...], vec_a: tuple[float, ...]) -> bool:
    """Return True iff maximization-oriented vector `vec_b` strictly dominates `vec_a`."""
    if not all(b >= a for b, a in zip(vec_b, vec_a)):
        return False
    return any(b > a for b, a in zip(vec_b, vec_a))


def assign_pareto_layers(
    rows: Sequence[dict[str, Any]],
    objectives: Sequence[tuple[str, str]] = LEGACY_VINA_PARETO_OBJECTIVES,
    key_field: str = "code",
) -> dict[str, int]:
    """Perform deterministic non-dominated Pareto layer peeling.

    Layer `1` denotes the non-dominated Pareto front; each subsequent layer is
    the non-dominated front after peeling away prior layers.

    Args:
        rows: Mapping records containing `key_field` and all objective columns.
        objectives: Sequence of `(column_name, direction)` pairs where
            `direction` is `"min"` or `"max"`.
        key_field: Unique identifier column name in `rows`.

    Returns:
        Mapping from record key (`str`) to 1-indexed Pareto front layer (`int`).

    Raises:
        ValueError: If `objectives` is empty, keys are duplicated, an objective
            value is missing or non-finite, or `direction` is invalid.
        RuntimeError: If layer peeling fails to identify a non-dominated front.
    """
    if not rows:
        return {}
    if not objectives:
        raise ValueError("objectives cannot be empty.")

    vectors: dict[str, tuple[float, ...]] = {}
    ordered_keys: list[str] = []
    for row in rows:
        key = str(row[key_field])
        if key in vectors:
            raise ValueError(f"Duplicate key_field '{key}' passed to assign_pareto_layers.")
        vals: list[float] = []
        for field, direction in objectives:
            raw = row.get(field)
            if raw is None or raw == "":
                raise ValueError(f"Missing Pareto objective '{field}' for {key}.")
            num = float(raw)
            if not math.isfinite(num):
                raise ValueError(f"Non-finite Pareto objective '{field}={raw}' for {key}.")
            if direction == "min":
                vals.append(-num)
            elif direction == "max":
                vals.append(num)
            else:
                raise ValueError(f"Invalid objective direction '{direction}' for '{field}'.")
        vectors[key] = tuple(vals)
        ordered_keys.append(key)

    remaining = list(ordered_keys)
    layers: dict[str, int] = {}
    current_layer = 1

    while remaining:
        front: list[str] = []
        for k_a in remaining:
            vec_a = vectors[k_a]
            dominated = any(
                _dominates(vectors[k_b], vec_a) for k_b in remaining if k_a != k_b
            )
            if not dominated:
                front.append(k_a)
        if not front:
            raise RuntimeError("Non-dominated layer peeling failed to identify a front.")
        for k in front:
            layers[k] = current_layer
        front_set = set(front)
        remaining = [k for k in remaining if k not in front_set]
        current_layer += 1

    return layers


def rank_and_annotate_cohort(
    merged_rows: Sequence[dict[str, Any]],
    objectives: Sequence[tuple[str, str]] = PARETO_OBJECTIVES,
) -> dict[str, Any]:
    """Compute Pareto layers across all 86 library entries and the 53 plant-documented subset.

    Args:
        merged_rows: Sequence of 87 compound records (`PRA` + 86 library entries).
        objectives: Objective `(column, direction)` specification.

    Returns:
        Dictionary containing annotated rows, cohort counts, and Front 1 subsets.
    """
    non_ref = [r for r in merged_rows if r["code"] != "PRA"]
    plant_yes = [
        r for r in non_ref if str(r.get("documented_in_plants", "")) == "Yes"
    ]

    layers_all86 = assign_pareto_layers(non_ref, objectives, key_field="code")
    layers_plant = assign_pareto_layers(plant_yes, objectives, key_field="code")

    annotated: list[dict[str, Any]] = []
    for raw_row in merged_rows:
        row = dict(raw_row)
        code = str(row["code"])
        l86 = layers_all86.get(code, "")
        l_plant = layers_plant.get(code, "")
        row["is_reference_ligand"] = code == "PRA"
        row["pareto_layer_all86"] = l86
        row["pareto_front1_all86"] = l86 == 1
        row["pareto_layer_plant_yes"] = l_plant
        row["pareto_front1_plant_yes"] = l_plant == 1
        annotated.append(row)

    front1_all86 = [r for r in annotated if r["pareto_front1_all86"]]
    front1_plant = [r for r in annotated if r["pareto_front1_plant_yes"]]

    return {
        "rows": annotated,
        "cohort_counts": {
            "total_compounds": len(annotated),
            "all_86_non_reference": len(non_ref),
            "plant_documented_53": len(plant_yes),
            "front1_all86_count": len(front1_all86),
            "front1_plant_yes_count": len(front1_plant),
            "max_pareto_layer_all86": max(layers_all86.values()) if layers_all86 else 0,
            "max_pareto_layer_plant_yes": max(layers_plant.values()) if layers_plant else 0,
        },
        "front1_all86": front1_all86,
        "front1_plant_yes": front1_plant,
    }
