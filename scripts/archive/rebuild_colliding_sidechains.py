"""Rebuild colliding reconstructed side chains with hard chemical-graph and Reduce checks.

Run with phenix.python. Only the target reconstructed atoms listed in the
acceptance record may move; all 2,217 experimental atoms and all other 26
reconstructed residues remain strictly fixed.
"""
import argparse
from datetime import datetime
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

import iotbx.pdb
import numpy as np
from cctbx.eltbx.van_der_waals_radii import vdw
from mmtbx.building import generate_sidechain_clusters
from mmtbx.monomer_library import idealized_aa, server
from mmtbx.rotamer.rotamer_eval import RotamerEval
from mmtbx.validation.clashscore import check_and_add_hydrogen, clashscore
from scitbx.array_family import flex

from rebuild_coupled_pair import rotate
from rebuild_sidechains import anchor_basis, digest, identity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import (
    CCTBX_VDW_RADII,
    audit_reduce_hydrogen_counts,
    build_chemical_graph_exclusions,
)


def _normalize_element(raw_element: str, atom_name: str) -> str:
    candidate = raw_element.strip()
    if not candidate:
        stripped = atom_name.strip().lstrip("0123456789")
        candidate = stripped[:1] if stripped else ""
    return candidate[0].upper() + candidate[1:].lower() if len(candidate) > 1 else candidate.upper()


def hierarchy_to_atoms(hierarchy):
    rows = []
    for chain in hierarchy.only_model().chains():
        for rg in chain.residue_groups():
            ag = rg.only_atom_group()
            resseq_str = rg.resseq.strip()
            icode = rg.icode.strip()
            res_id = f"{resseq_str}{icode}"
            for atom in ag.atoms():
                name = atom.name.strip()
                element = _normalize_element(atom.element, name)
                rows.append(
                    {
                        "chain": chain.id,
                        "resseq": int(resseq_str),
                        "resseq_str": resseq_str,
                        "icode": icode,
                        "res_id": res_id,
                        "resname": ag.resname.strip(),
                        "name": name,
                        "element": element,
                        "is_hydrogen": element in {"H", "D"},
                        "xyz": np.array(atom.xyz, dtype=float),
                        "key": (chain.id, res_id, name),
                    }
                )
    return rows


def make_hydrogenated_ideal(resname: str, ideals):
    ideal_h = ideals[resname.lower()].deep_copy()
    with tempfile.NamedTemporaryFile("w", suffix=".pdb") as tf:
        tf.write(ideal_h.as_pdb_string())
        tf.flush()
        h_text, _ = check_and_add_hydrogen(
            file_name=tf.name,
            keep_hydrogens=False,
            do_flips=False,
            log=io.StringIO(),
        )
    return (
        iotbx.pdb.input(lines=h_text, source_info=resname)
        .construct_hierarchy()
        .only_model()
        .only_chain()
        .only_residue_group()
        .only_atom_group()
    )


def anchor_triple_from_target(target_entry: dict, movable_names: set[str]):
    anchors = target_entry["anchors"]
    if len(anchors) != 3:
        raise ValueError(f"Expected 3 anchor atoms for {target_entry}, got {anchors}")
    # anchors in acceptance record are listed [plane, previous, pivot], e.g. ["N", "CA", "CB"]
    plane, previous, pivot = anchors
    if set(anchors) & movable_names:
        raise ValueError(f"Anchor atom overlaps moving atoms for {target_entry}")
    return pivot, previous, plane


def evaluate_exact(trial_hierarchy, key: tuple[str, str]):
    val = clashscore(
        pdb_hierarchy=trial_hierarchy,
        keep_hydrogens=False,
        do_flips=False,
        nuclear=False,
        verbose=False,
        out=io.StringIO(),
    )
    rows = json.loads(val.as_JSON())["flat_results"]
    local = [
        r
        for r in rows
        if (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip()) == key
        or (r["target_chain_id"].strip(), r["target_resseq"].strip() + r["target_icode"].strip()) == key
    ]
    h_text, _ = check_and_add_hydrogen(
        pdb_hierarchy=trial_hierarchy.deep_copy(),
        keep_hydrogens=False,
        do_flips=False,
        log=io.StringIO(),
    )
    h_hier = iotbx.pdb.input(lines=h_text, source_info="exact_h_check").construct_hierarchy()
    h_audit = audit_reduce_hydrogen_counts(hierarchy_to_atoms(h_hier))
    local_h_anomalies = [a for a in h_audit["anomalies"] if (a["chain"], a["residue"]) == key]
    return {
        "local_clashes": local,
        "local_clash_count": len(local),
        "local_squared_overlap": sum(float(r["overlap"]) ** 2 for r in local),
        "global_clashscore": val.get_clashscore(),
        "local_missing_h_anomalies": local_h_anomalies,
        "total_h_anomalies": h_audit["anomaly_count"],
    }


def evaluate_exact_lightweight(trial_hierarchy, key: tuple[str, str]):
    val = clashscore(
        pdb_hierarchy=trial_hierarchy,
        keep_hydrogens=False,
        do_flips=False,
        nuclear=False,
        verbose=False,
        out=io.StringIO(),
    )
    rows = json.loads(val.as_JSON())["flat_results"]
    local = [
        r
        for r in rows
        if (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip()) == key
        or (r["target_chain_id"].strip(), r["target_resseq"].strip() + r["target_icode"].strip()) == key
    ]
    return {
        "local_clashes": local,
        "local_clash_count": len(local),
        "local_squared_overlap": sum(float(r["overlap"]) ** 2 for r in local),
        "global_clashscore": val.get_clashscore(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--preparation-record", type=Path, required=True)
    parser.add_argument("--acceptance-record", type=Path, required=True)
    parser.add_argument("--reference-cif", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-exact-checks", type=int, default=40)
    args = parser.parse_args()
    if args.max_exact_checks < 1:
        parser.error("Positive --max-exact-checks required.")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    prep = json.loads(args.preparation_record.read_text(encoding="utf-8"))
    acceptance = json.loads(args.acceptance_record.read_text(encoding="utf-8"))
    if acceptance.get("starting_model_sha256"):
        if digest(args.model) != acceptance["starting_model_sha256"]:
            raise ValueError("Input model SHA-256 differs from acceptance starting_model_sha256.")

    added = {
        (r["working_chain"], r["residue"].split(":")[1], name)
        for r in prep["repair_proposal"]["missing_heavy_atoms"]
        for name in r["atoms"]
    }
    target_entries = acceptance["targets"]
    target_keys = [(r["chain"], str(r["residue"])) for r in target_entries]
    if len(set(target_keys)) != len(target_keys):
        raise ValueError("Duplicate target residues.")

    heavy = iotbx.pdb.input(file_name=str(args.model)).construct_hierarchy()
    heavy.atoms().reset_i_seq()
    hatoms = list(heavy.atoms())
    hkeys = [identity(atom) for atom in hatoms]
    hmap = {k: i for i, k in enumerate(hkeys)}
    if len(hmap) != len(hkeys):
        raise ValueError("Duplicate heavy-atom identities in input.")
    hxyz = np.array(heavy.atoms().extract_xyz(), dtype=float)
    original_xyz = hxyz.copy()
    hgroups = {
        (c.id, rg.resseq.strip() + rg.icode.strip()): rg.only_atom_group()
        for c in heavy.only_model().chains()
        for rg in c.residue_groups()
    }

    target_moving_keys = set()
    for entry in target_entries:
        key = (entry["chain"], str(entry["residue"]))
        for name in entry["moving_atoms"]:
            atom_key = (*key, name)
            if atom_key not in added:
                raise ValueError(f"Target moving atom {atom_key} is not a recorded reconstructed atom.")
            target_moving_keys.add(atom_key)

    heavy_records = hierarchy_to_atoms(heavy)
    heavy_excl = build_chemical_graph_exclusions(heavy_records, max_hops=3)
    hradii = np.array([CCTBX_VDW_RADII[_normalize_element(a.element, a.name)] for a in hatoms], dtype=float)

    ref_hier = iotbx.pdb.input(file_name=str(args.reference_cif)).construct_hierarchy()
    ref_atoms = [a for a in ref_hier.atoms() if a.parent().resname == "KNT" and a.element.strip() not in {"H", "D"}]
    if len(ref_atoms) != 36:
        raise ValueError("Expected 36 reference KNT heavy atoms.")
    ref_xyz = np.array([a.xyz for a in ref_atoms], dtype=float)
    ref_radii = np.array([vdw.table[a.element.strip().capitalize()] for a in ref_atoms], dtype=float)

    mon = server.server()
    ideals = idealized_aa.residue_dict()
    evaluator = RotamerEval(mon_lib_srv=mon, data_version="8000")

    # Pre-check fixed environment once; H counts and exclusions do not change per trial of a single residue.
    residue_reports = []
    for entry in target_entries:
        key = (entry["chain"], str(entry["residue"]))
        ag = hgroups[key]
        if ag.resname.strip() != entry["resname"]:
            raise ValueError(f"Resname mismatch at {key}: {ag.resname} vs {entry['resname']}")
        names = [a.name.strip() for a in ag.atoms()]
        moving_heavy = [i for i, n in enumerate(names) if (*key, n) in target_moving_keys]
        movable_heavy_names = {names[i] for i in moving_heavy}
        if movable_heavy_names != set(entry["moving_atoms"]):
            raise ValueError(f"Moving atoms mismatch at {key}")
        m_idx = np.array([hmap[(*key, names[i])] for i in moving_heavy], dtype=int)

        pivot, previous, plane = anchor_triple_from_target(entry, movable_heavy_names)
        actual = {a.name.strip(): np.array(a.xyz, dtype=float) for a in ag.atoms()}
        actual_frame = anchor_basis({"CB": actual[pivot], "CA": actual[previous], "N": actual[plane]})

        hi = make_hydrogenated_ideal(ag.resname, ideals)
        hinames = [a.name.strip() for a in hi.atoms()]
        hielem = [_normalize_element(a.element, a.name) for a in hi.atoms()]
        hiradii = np.array([CCTBX_VDW_RADII[e] for e in hielem], dtype=float)
        hixyz0 = np.array([a.xyz for a in hi.atoms()], dtype=float)
        hi_heavy_idx = [i for i, e in enumerate(hielem) if e != "H"]
        hi_mobile_idx = [
            i
            for i, (n, e) in enumerate(zip(hinames, hielem))
            if n in movable_heavy_names
            or (
                e == "H"
                and hinames[min(hi_heavy_idx, key=lambda j: float(np.linalg.norm(hixyz0[i] - hixyz0[j])))]
                in movable_heavy_names
            )
        ]
        hi_map = {n: hixyz0[i] for i, n in enumerate(hinames)}
        lf0 = anchor_basis({"CB": hi_map[pivot], "CA": hi_map[previous], "N": hi_map[plane]})
        tr0 = lf0 @ actual_frame.T
        tmpl_xyz = np.array([(hixyz0[i] - hi_map[pivot]) @ tr0 + actual[pivot] for i in range(len(hinames))])
        for i, n in enumerate(hinames):
            if n in actual and n not in movable_heavy_names:
                tmpl_xyz[i] = actual[n]
        tmpl_hi = hi.detached_copy()
        tmpl_hi.atoms().set_xyz(flex.vec3_double(tmpl_xyz.tolist()))

        fixed_heavy_hi = {
            i for i, (n, e) in enumerate(zip(hinames, hielem)) if e != "H" and n not in movable_heavy_names
        }
        clusters = [
            cl
            for cl in generate_sidechain_clusters(tmpl_hi, mon)
            if not (set(cl.atoms_to_rotate) & fixed_heavy_hi)
            and any(hinames[i] in movable_heavy_names for i in cl.atoms_to_rotate)
        ]

        # Current environment excluding all target residues still being resolved or the current target
        cur_heavy = heavy.deep_copy()
        cur_heavy.atoms().set_xyz(flex.vec3_double(hxyz.tolist()))
        hs_text, _ = check_and_add_hydrogen(
            pdb_hierarchy=cur_heavy, keep_hydrogens=False, do_flips=False, log=io.StringIO()
        )
        hh = iotbx.pdb.input(lines=hs_text, source_info="env_h").construct_hierarchy()
        env_atoms = [a for a in hh.atoms() if identity(a)[:2] != key]
        env_xyz = np.array([a.xyz for a in env_atoms], dtype=float)
        env_radii = np.array([CCTBX_VDW_RADII[_normalize_element(a.element, a.name)] for a in env_atoms], dtype=float)

        conformations = []
        if key == ("A", "183"):
            strategy = "full_5deg_chi3_chi4_scan_anchored_on_CB_CG_CD"
            if len(clusters) != 2:
                raise ValueError(f"Expected 2 rotatable clusters for A:LYS183, got {len(clusters)}")
            # Vectorize the 5-degree 2D grid heavy-atom positions before rotamer/H checks
            base_hpos_list = []
            ang_pairs = []
            hi_name_to_idx_tmp = {n: i for i, n in enumerate(hinames)}
            heavy_in_hi_tmp = [hi_name_to_idx_tmp[names[i]] for i in moving_heavy]
            tx_list = []
            for a1 in range(0, 360, 5):
                t1 = rotate(tmpl_xyz, tmpl_xyz[clusters[0].axis[0]], tmpl_xyz[clusters[0].axis[1]], clusters[0].atoms_to_rotate, float(a1))
                for a2 in range(0, 360, 5):
                    t2 = rotate(t1, t1[clusters[1].axis[0]], t1[clusters[1].axis[1]], clusters[1].atoms_to_rotate, float(a2))
                    base_hpos_list.append(t2[heavy_in_hi_tmp])
                    ang_pairs.append((float(a1), float(a2)))
                    tx_list.append(t2)
            # Only run expensive RotamerEval on heavy-clean conformations
            for idx_g, (a_pair, tx) in enumerate(zip(ang_pairs, tx_list)):
                conformations.append((f"grid({int(a_pair[0])},{int(a_pair[1])})", a_pair, tx))
        else:
            if key == ("A", "59"):
                offsets_grid = [(-15.0, -10.0, 0.0, 10.0, 15.0)] * len(clusters)
                strategy = "library_rotamers_plus_10_15deg_offsets_anchored_on_N_CA_CB"
            elif key == ("B", "265"):
                offsets_grid = [
                    (-15.0, -10.0, 0.0, 10.0, 15.0),
                    (-15.0, -10.0, 0.0, 10.0, 15.0),
                    (-10.0, 0.0, 10.0),
                    (-10.0, 0.0, 10.0),
                ]
                strategy = "library_rotamers_plus_chi12_10_15deg_chi34_10deg_anchored_on_N_CA_CB"
            else:
                offsets_grid = [(-10.0, 0.0, 10.0)] * len(clusters)
                strategy = "library_rotamers_plus_10deg_offsets"
            it = mon.rotamer_iterator(
                comp_id=ag.resname,
                atom_names=tmpl_hi.atoms().extract_name(),
                sites_cart=tmpl_hi.atoms().extract_xyz(),
                fine_sampling=True,
            )
            if it is None or it.problem_message:
                raise ValueError(f"Rotamer library failed for {key}")
            bases = []
            seen_b = set()
            for rot, sites in it:
                sxyz = np.array(sites, dtype=float)
                for i, n in enumerate(hinames):
                    if n in actual and n not in movable_heavy_names:
                        sxyz[i] = actual[n]
                fp = tuple(np.round(sxyz[hi_mobile_idx], 4).ravel())
                if fp in seen_b:
                    continue
                seen_b.add(fp)
                bases.append((rot.id, sxyz))
            for rid, bxyz in bases:
                for offs in itertools.product(*offsets_grid):
                    tx = bxyz.copy()
                    for cl, ang in zip(clusters, offs):
                        if ang != 0.0:
                            tx = rotate(tx, tx[cl.axis[0]], tx[cl.axis[1]], cl.atoms_to_rotate, ang)
                    conformations.append((rid, tuple(offs), tx))

        # Vectorized prefilter: restrict neighbor protein/KNT atoms to within 12 A of pivot atom
        pivot_xyz = actual[pivot]
        near_prot_mask = np.linalg.norm(hxyz - pivot_xyz, axis=1) < 12.0
        near_idx_per_m = [
            np.array([j for j in np.flatnonzero(near_prot_mask) if j not in heavy_excl[int(mi)]], dtype=int)
            for mi in m_idx
        ]
        near_env_mask = np.linalg.norm(env_xyz - pivot_xyz, axis=1) < 12.0
        near_env_xyz = env_xyz[near_env_mask]
        near_env_rad = env_radii[near_env_mask]

        hi_name_to_idx = {n: i for i, n in enumerate(hinames)}
        heavy_in_hi = [hi_name_to_idx[names[i]] for i in moving_heavy]

        # Fast batch vectorized heavy-atom prefilter across ALL conformations at once
        all_hpos = np.array([tx[heavy_in_hi] for _, _, tx in conformations], dtype=float)  # (N, M, 3)
        keep_mask = np.ones(len(conformations), dtype=bool)
        max_ov_arr = np.full(len(conformations), -np.inf, dtype=float)
        min_d_arr = np.full(len(conformations), np.inf, dtype=float)
        for row, (mi, n_idx) in enumerate(zip(m_idx, near_idx_per_m)):
            if len(n_idx) == 0:
                continue
            pts = all_hpos[:, row, :]  # (N, 3)
            d_mat = np.linalg.norm(pts[:, None, :] - hxyz[None, n_idx, :], axis=2)  # (N, K)
            ov_mat = hradii[int(mi)] + hradii[None, n_idx] - d_mat
            row_min_d = d_mat.min(axis=1)
            row_max_ov = ov_mat.max(axis=1)
            min_d_arr = np.minimum(min_d_arr, row_min_d)
            max_ov_arr = np.maximum(max_ov_arr, row_max_ov)
            keep_mask &= (row_max_ov <= 0.4) & (row_min_d >= 2.5)
        ref_d_all = np.linalg.norm(all_hpos[:, :, None, :] - ref_xyz[None, None, :, :], axis=3)
        ref_ov_all = hradii[None, m_idx, None] + ref_radii[None, None, :] - ref_d_all
        ref_min_d = ref_d_all.min(axis=(1, 2))
        ref_max_ov = ref_ov_all.max(axis=(1, 2))
        min_d_arr = np.minimum(min_d_arr, ref_min_d)
        max_ov_arr = np.maximum(max_ov_arr, ref_max_ov)
        keep_mask &= (ref_max_ov <= 0.4) & (ref_min_d >= 2.5)

        prescreened = []
        seen_pos = set()
        for idx_conf in np.flatnonzero(keep_mask).tolist():
            rot_id, offs, tx = conformations[idx_conf]
            hpos = all_hpos[idx_conf]
            fp = tuple(np.round(hpos, 4).ravel())
            if fp in seen_pos:
                continue
            seen_pos.add(fp)

            trial_ag = ag.detached_copy()
            for atom in trial_ag.atoms():
                n = atom.name.strip()
                if n in movable_heavy_names:
                    atom.xyz = tuple(tx[hi_name_to_idx[n]])
            category = evaluator.evaluate_residue_2(trial_ag)
            if category not in {"Favored", "Allowed"}:
                continue
            rot_score = float(evaluator.evaluate(ag.resname, evaluator.chi_angles(trial_ag)))

            mpos = tx[hi_mobile_idx]
            mrad = hiradii[hi_mobile_idx]
            aov = mrad[:, None] + near_env_rad[None, :] - np.linalg.norm(mpos[:, None, :] - near_env_xyz[None, :, :], axis=2)
            aexc = np.maximum(aov - 0.4, 0.0)
            approx_nc = int(np.count_nonzero(aexc))
            approx_sq = float(np.dot(aexc.ravel(), aexc.ravel()))
            prescreened.append(
                {
                    "sort_key": (approx_nc, approx_sq, 0 if category == "Favored" else 1, -rot_score, sum(abs(v) for v in offs)),
                    "library_rotamer": rot_id,
                    "offsets_degrees": list(offs),
                    "category": category,
                    "rotamer_score": rot_score,
                    "approx_h_clash_count": approx_nc,
                    "approx_h_excess_squared": approx_sq,
                    "max_heavy_vdw_overlap": float(max_ov_arr[idx_conf]),
                    "min_heavy_distance": float(min_d_arr[idx_conf]),
                    "heavy_positions": hpos,
                }
            )
        if not prescreened:
            raise ValueError(f"No heavy-clean non-outlier candidates found for {key}")
        prescreened.sort(key=lambda item: item["sort_key"])

        # Ensure top Favored candidates are also included in exact evaluation batch if available
        top_batch = list(prescreened[: args.max_exact_checks])
        favored_extra = [item for item in prescreened[args.max_exact_checks :] if item["category"] == "Favored"][:10]
        seen_batch_fp = {tuple(np.round(x["heavy_positions"], 4).ravel()) for x in top_batch}
        for item in favored_extra:
            fp = tuple(np.round(item["heavy_positions"], 4).ravel())
            if fp not in seen_batch_fp:
                top_batch.append(item)
                seen_batch_fp.add(fp)

        exact_evals = []
        best = None
        for idx_c, item in enumerate(top_batch):
            trial_xyz = hxyz.copy()
            trial_xyz[m_idx] = item["heavy_positions"]
            trial_h = heavy.deep_copy()
            trial_h.atoms().set_xyz(flex.vec3_double(trial_xyz.tolist()))
            exact = evaluate_exact_lightweight(trial_h, key)
            if exact["local_clash_count"] == 0:
                exact_full = evaluate_exact(trial_h, key)
                exact = exact_full
            else:
                exact["local_missing_h_anomalies"] = []
                exact["total_h_anomalies"] = None
            exact_rank = (
                len(exact["local_missing_h_anomalies"]),
                exact["local_clash_count"],
                exact["local_squared_overlap"],
                0 if item["category"] == "Favored" else 1,
                -item["rotamer_score"],
                item["max_heavy_vdw_overlap"],
                idx_c,
            )
            eval_record = {
                "batch_index": idx_c,
                "library_rotamer": item["library_rotamer"],
                "offsets_degrees": item["offsets_degrees"],
                "category": item["category"],
                "rotamer_score": item["rotamer_score"],
                "approx_h_clash_count": item["approx_h_clash_count"],
                "max_heavy_vdw_overlap": item["max_heavy_vdw_overlap"],
                "min_heavy_distance": item["min_heavy_distance"],
                **exact,
            }
            exact_evals.append(eval_record)
            if best is None or exact_rank < best[0]:
                best = (exact_rank, item["heavy_positions"], eval_record)
            if len(exact["local_missing_h_anomalies"]) == 0 and exact["local_clash_count"] == 0:
                if item["category"] == "Favored" or not any(x["category"] == "Favored" for x in top_batch):
                    break

        _, chosen_pos, chosen_eval = best
        if chosen_eval["local_clash_count"] != 0 or chosen_eval["local_missing_h_anomalies"]:
            raise ValueError(f"Failed to find zero-clash complete-H solution for {key}: {chosen_eval}")
        hxyz[m_idx] = chosen_pos
        print(
            f"{key}: checked {len(exact_evals)} exact (of {len(prescreened)} heavy-clean); "
            f"selected {chosen_eval['library_rotamer']} offs={chosen_eval['offsets_degrees']} "
            f"cat={chosen_eval['category']} score={chosen_eval['rotamer_score']:.4f} "
            f"min_heavy_d={chosen_eval['min_heavy_distance']:.3f} A local_clashes=0",
            flush=True,
        )
        residue_reports.append(
            {
                "chain": key[0],
                "residue": key[1],
                "resname": ag.resname.strip(),
                "anchors": [plane, previous, pivot],
                "moving_atoms": sorted(movable_heavy_names),
                "strategy": strategy,
                "conformations_generated": len(conformations),
                "heavy_clean_nonoutlier_candidates": len(prescreened),
                "exact_evaluations_count": len(exact_evals),
                "selected": chosen_eval,
                "exact_evaluations": exact_evals,
            }
        )

    # Final simultaneous verification on combined coordinates for all 3 targets
    all_target_indices = {
        hmap[(*key, name)]
        for entry in target_entries
        for key in [(entry["chain"], str(entry["residue"]))]
        for name in entry["moving_atoms"]
    }
    fixed_indices = [i for i in range(len(hatoms)) if i not in all_target_indices]
    if not np.array_equal(hxyz[fixed_indices], original_xyz[fixed_indices]):
        raise ValueError("Unselected coordinate changed.")

    heavy.atoms().set_xyz(flex.vec3_double(hxyz.tolist()))
    final_cross_checks = {}
    for entry in target_entries:
        key = (entry["chain"], str(entry["residue"]))
        ex = evaluate_exact(heavy, key)
        if ex["local_clash_count"] != 0 or ex["local_missing_h_anomalies"]:
            raise ValueError(f"Simultaneous verification failed for {key}: {ex}")
        final_cross_checks[f"{key[0]}:{key[1]}"] = {
            "local_clash_count": ex["local_clash_count"],
            "local_missing_h_count": len(ex["local_missing_h_anomalies"]),
            "total_h_anomalies": ex["total_h_anomalies"],
            "global_clashscore": ex["global_clashscore"],
        }

    candidate = output / "candidate.pdb"
    heavy.write_pdb_file(file_name=str(candidate), append_end=True)
    saved = iotbx.pdb.input(file_name=str(candidate)).construct_hierarchy()
    saved_map = {identity(atom): np.array(atom.xyz, dtype=float) for atom in saved.atoms()}
    if set(saved_map) != set(hmap):
        raise ValueError("Candidate atom identities changed on PDB serialization.")
    if any(not np.array_equal(saved_map[hkeys[i]], original_xyz[i]) for i in fixed_indices):
        raise ValueError("Unselected heavy coordinate changed during serialization.")

    manifest = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "rebuilt_candidate_pending_independent_qc",
        "input": str(args.model),
        "input_sha256": digest(args.model),
        "candidate": str(candidate),
        "candidate_sha256": digest(candidate),
        "script_sha256": digest(Path(__file__)),
        "preparation_record": str(args.preparation_record),
        "preparation_sha256": digest(args.preparation_record),
        "acceptance_record": str(args.acceptance_record),
        "acceptance_sha256": digest(args.acceptance_record),
        "reference_cif": str(args.reference_cif),
        "reference_sha256": digest(args.reference_cif),
        "rebuilt_atom_count": len(all_target_indices),
        "experimental_atoms_moved": 0,
        "unselected_atoms_moved": 0,
        "total_atoms": len(hatoms),
        "method": (
            "Ideal Phenix residue geometry anchored strictly on fixed parent atoms; "
            "library rotamers + local torsion offsets for A:GLN59 and B:LYS265; "
            "full 5-degree (chi3, chi4) scan for A:LYS183; hard chemical-graph heavy-atom "
            "filter (vdW overlap <= 0.4 A and distance >= 2.5 A) before Reduce/Probe and H-count QC."
        ),
        "targets": residue_reports,
        "final_simultaneous_checks": final_cross_checks,
        "elapsed_seconds": time.monotonic() - start,
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "candidate": str(candidate),
                "rebuilt_atom_count": manifest["rebuilt_atom_count"],
                "final_simultaneous_checks": final_cross_checks,
                "elapsed_seconds": manifest["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
