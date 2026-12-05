"""Locally minimize recorded added atoms while fixing every other atom.

Explicit CLI job for use from a terminal or a marimo run button. This does
not sample rotamers, assign protonation, or accept a model for docking.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import time

import gemmi
import modeller
from modeller.optimizers import ConjugateGradients
from modeller.scripts import complete_pdb
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_coordinates(model):
    result = {}
    for atom in model.atoms:
        key = (atom.residue.chain.name, atom.residue.num, atom.name)
        if key in result:
            raise ValueError(f'Duplicate model atom identity: {key}')
        result[key] = np.array([atom.x, atom.y, atom.z])
    return result


def pdb_coordinates(path):
    result = {}
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError('Expected one structural model.')
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                key = (chain.name, str(residue.seqid), atom.name)
                if key in result:
                    raise ValueError(f'Duplicate PDB atom identity: {key}')
                result[key] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation-record', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-iterations', type=int, default=500)
    parser.add_argument('--min-atom-shift', type=float, default=0.001)
    args = parser.parse_args()
    if args.max_iterations <= 0 or not np.isfinite(args.min_atom_shift) or args.min_atom_shift <= 0:
        parser.error('Iteration limit and shift tolerance must be positive and finite.')
    preparation = json.loads(args.preparation_record.read_text())
    source = Path(preparation['output']).resolve()
    if digest(source) != preparation['output_sha256']:
        raise ValueError('Source hash differs from the recorded repair draft.')
    added = {
        (row['working_chain'], row['residue'].split(':')[1], atom)
        for row in preparation['repair_proposal']['missing_heavy_atoms']
        for atom in row['atoms']
    }
    if len(added) != preparation['atoms_added']:
        raise ValueError('Added-atom manifest is inconsistent.')
    original_pdb = pdb_coordinates(source)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'schema_version': 1, 'status': 'running',
        'started_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'source': str(source), 'source_sha256': digest(source),
        'preparation_record': str(args.preparation_record),
        'preparation_record_sha256': digest(args.preparation_record),
        'script_sha256': digest(Path(__file__)),
        'modeller_version': modeller.__version__,
        'method': 'Conjugate-gradient local minimization of all recorded added atoms; no rotamer sampling',
        'settings': {'max_iterations': args.max_iterations,
                     'min_atom_shift_angstrom': args.min_atom_shift,
                     'patch_default': False, 'dynamic_sphere': True,
                     'nonbonded_sel_atoms': 1, 'restraints': 'stereo',
                     'spline_on_site': False, 'seed': None,
                     'seed_note': 'No randomization requested.'},
        'mobile_atoms': [list(key) for key in sorted(added)],
        'limitations': ['Terminal chemistry remains unresolved.',
                       'No manual disulfide patches applied in MODELLER; review before physical interpretation.',
                       'Candidate requires independent geometry, rotamer and clash assessment.'],
    }
    manifest_path = output/'run.json'
    start = time.monotonic()
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        modeller.log.verbose()
        env = modeller.Environ()
        env.libs.topology.read(file='$(LIB)/top_heav.lib')
        env.libs.parameters.read(file='$(LIB)/par.lib')
        model = complete_pdb(env, str(source), transfer_res_num=True, patch_default=False)
        before = model_coordinates(model)
        if set(before) != set(original_pdb) or not added <= set(before):
            raise ValueError('MODELLER changed input atom identities or mobile selection is invalid.')
        if len(model.residues) != preparation['residues'] or len(model.chains) != 2:
            raise ValueError('Unexpected residue count or chain segmentation.')
        read_error = max(float(np.linalg.norm(before[k]-original_pdb[k])) for k in before)
        if read_error > 0.0001:
            raise ValueError('Unexpected coordinate change while loading the draft.')
        mobile = [a for a in model.atoms
                  if (a.residue.chain.name, a.residue.num, a.name) in added]
        if len(mobile) != len(added):
            raise ValueError('Incorrect mobile atom selection.')
        model.env.edat.dynamic_sphere = True
        model.env.edat.nonbonded_sel_atoms = 1
        model.restraints.make(modeller.Selection(model), restraint_type='stereo', spline_on_site=False)
        ConjugateGradients().optimize(modeller.Selection(mobile),
            max_iterations=args.max_iterations, min_atom_shift=args.min_atom_shift)
        after = model_coordinates(model)
        if set(before) != set(after) or not all(np.isfinite(x).all() for x in after.values()):
            raise ValueError('Atom identities changed or coordinates are nonfinite.')
        frozen = set(before)-added
        displacement = max(float(np.linalg.norm(after[k]-before[k])) for k in frozen)
        if displacement != 0.0:
            raise ValueError('A frozen atom moved.')
        candidate = output/'candidate.pdb'
        model.write(file=str(candidate))
        written = pdb_coordinates(candidate)
        if set(written) != set(before):
            raise ValueError('PDB roundtrip changed atom identities.')
        serialized_fixed_displacement = max(float(np.linalg.norm(written[k]-original_pdb[k])) for k in frozen)
        if serialized_fixed_displacement > 0.001:
            raise ValueError('Fixed coordinates changed beyond PDB rounding tolerance.')
        if digest(source) != manifest['source_sha256']:
            raise ValueError('Source file changed during minimization.')
        manifest.update(status='candidate_generated_pending_qc',
            candidate=str(candidate), candidate_sha256=digest(candidate),
            total_atoms=len(after), mobile_atom_count=len(added), frozen_atom_count=len(frozen),
            residue_count=len(model.residues),
            chain_segments=[{'chain': c.name, 'residue_count': len(c.residues),
                             'first': c.residues[0].num, 'last': c.residues[-1].num}
                            for c in model.chains],
            maximum_frozen_atom_displacement_angstrom=displacement,
            maximum_serialized_frozen_atom_displacement_angstrom=serialized_fixed_displacement,
            all_coordinates_finite=True, input_unchanged=True)
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        manifest['elapsed_seconds'] = time.monotonic()-start
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ['status','mobile_atom_count','frozen_atom_count',
        'maximum_frozen_atom_displacement_angstrom','maximum_serialized_frozen_atom_displacement_angstrom','candidate']}))


if __name__ == '__main__':
    main()
