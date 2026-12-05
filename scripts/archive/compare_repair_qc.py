"""Compare matched local repair QC reports, separating added and fixed atoms."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(text):
    tail = text.rsplit('Summary', 1)[-1]
    patterns = {
        'clashscore': r'Clashscore\s*=\s*([\d.]+)',
        'rotamer_outliers_percent': r'Rotamer outliers\s*=\s*([\d.]+)',
        'ramachandran_outliers_percent': r'Ramachandran outliers\s*=\s*([\d.]+)',
        'ramachandran_favored_percent': r'favored\s*=\s*([\d.]+)',
        'bond_rmsd_angstrom': r'RMS\(bonds\)\s*=\s*([\d.]+)',
        'angle_rmsd_degrees': r'RMS\(angles\)\s*=\s*([\d.]+)',
        'molprobity_score': r'MolProbity score\s*=\s*([\d.]+)',
    }
    result = {}
    for field, pattern in patterns.items():
        match = re.search(pattern, tail)
        if not match:
            raise ValueError(f'Missing summary metric {field}')
        result[field] = float(match.group(1))
    return result


def geometry_outliers(text, title, atom_count, added):
    match = re.search(r'-{5,}\s*'+re.escape(title)+r'\s*-{5,}(.*?)(?=\n\s*-{5,}|\Z)', text, re.S)
    if not match:
        raise ValueError(f'Missing geometry section: {title}')
    rows, atoms = [], []
    for line in match.group(1).splitlines():
        atom = re.match(r'^\s+(\S+)\s+(-?\d+\w?)\s+([A-Z]{3})\s+(\S+)(.*)$', line)
        if not atom:
            continue
        chain, residue, resname, name, remainder = atom.groups()
        atoms.append({'chain': chain, 'residue': residue, 'resname': resname, 'atom': name})
        if remainder.strip():
            numbers = re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', remainder)
            if len(atoms) != atom_count or len(numbers) != 6:
                raise ValueError(f'Unrecognized geometry row: {line}')
            rows.append({'atoms': atoms, 'ideal': float(numbers[0]), 'model': float(numbers[1]),
                         'deviation_sigma': float(numbers[-1]),
                         'involves_reconstructed_atom': any((a['chain'], a['residue'], a['atom']) in added for a in atoms)})
            atoms = []
    if atoms:
        raise ValueError('Incomplete geometry atom group.')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation-record', type=Path, required=True)
    parser.add_argument('--optimization-manifest', type=Path, required=True)
    parser.add_argument('--qc-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prep = json.loads(args.preparation_record.read_text())
    added = {(r['working_chain'],r['residue'].split(':')[1],a)
             for r in prep['repair_proposal']['missing_heavy_atoms'] for a in r['atoms']}
    rebuilt_residues = {(c,r) for c,r,a in added}
    run_names = ['rejected-draft','modeller-candidate','modeller-all98-001']
    runs = {}
    rotamer_maps = {}
    for name in run_names:
        root = args.qc_root/name
        execution = json.loads((root/'run.json').read_text())
        if execution['status'] != 'completed' or not execution['input_unchanged']:
            raise ValueError(f'Invalid QC execution: {name}')
        if digest(Path(execution['input'])) != execution['input_sha256']:
            raise ValueError(f'QC input changed: {name}')
        text = (root/'molprobity.out').read_text()
        rotamers = json.loads((root/'rotalyze.json').read_text())
        all_rotamers = rotamers['flat_results']
        rotamer_maps[name] = {(r['chain_id'],r['resseq'].strip(),r['icode'].strip(),r['altloc']):r
                             for r in all_rotamers}
        outliers = [{'chain':r['chain_id'],'residue':r['resseq'].strip(),
                     'resname':r['resname'],'score':r['score'],
                     'contains_reconstructed_atoms':(r['chain_id'],r['resseq'].strip()) in rebuilt_residues}
                    for r in all_rotamers if r['outlier']]
        runs[name] = {'metrics':metrics(text), 'rotamer_outliers':outliers,
            'bond_length_outliers':geometry_outliers(text,'Bond lengths',2,added),
            'bond_angle_outliers':geometry_outliers(text,'Bond angles',3,added),
            'dihedral_outliers':geometry_outliers(text,'Dihedral angles',4,added),
            'input_sha256':execution['input_sha256'], 'execution_manifest':str(root/'run.json'),
            'report':str(root/'molprobity.out'), 'report_sha256':digest(root/'molprobity.out'),
            'rotalyze_json':str(root/'rotalyze.json'),'rotalyze_sha256':digest(root/'rotalyze.json')}
    reference_keys = set(rotamer_maps[run_names[0]])
    if any(set(rows) != reference_keys for rows in rotamer_maps.values()):
        raise ValueError('Rotamer comparisons use different residue sets.')
    if any(abs(rotamer_maps[n][k]['score']-rotamer_maps[run_names[0]][k]['score']) > 0.0001
           for n in run_names[1:] for k in reference_keys if (k[0],k[1]) not in rebuilt_residues):
        raise ValueError('Unexpected rotamer change in a fixed residue.')
    changes = []
    for key in sorted(reference_keys):
        values = {n:rotamer_maps[n][key]['evaluation'] for n in run_names}
        if len(set(values.values())) > 1:
            changes.append({'chain':key[0],'residue':key[1],
                            'resname':rotamer_maps[run_names[0]][key]['resname'],
                            'evaluations':values})
    optimization = json.loads(args.optimization_manifest.read_text())
    if optimization['candidate_sha256'] != runs[run_names[-1]]['input_sha256']:
        raise ValueError('Optimization and QC candidate hashes differ.')
    result = {'schema_version':1,'recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'status':'not_accepted_for_docking; residual reconstructed-sidechain geometry and rotamer outliers',
        'optimization_manifest':str(args.optimization_manifest),
        'optimization_manifest_sha256':digest(args.optimization_manifest),
        'optimization_integrity':{k:optimization[k] for k in [
            'mobile_atom_count','frozen_atom_count','residue_count','chain_segments',
            'maximum_frozen_atom_displacement_angstrom',
            'maximum_serialized_frozen_atom_displacement_angstrom','all_coordinates_finite','input_unchanged']},
        'runs':runs,'rotamer_evaluation_changes':changes,
        'comparison_checks':{'same_rotamer_residue_set':True,'fixed_residue_rotamer_scores_unchanged':True},
        'interpretation':['All-98 local minimization improved aggregate geometry and clash metrics.',
            'Residue-level reconstructed-atom outliers remain, so aggregate improvement is insufficient for acceptance.',
            'Seven rotamer outliers are in completely frozen residues; do not remodel them solely to improve a global score.',
            'Predefined 500-iteration local minimization is a candidate-generation trial, not proof of global convergence or discrete rotamer sampling.'],
        'next_step':'Explicit conformational rebuilding of unresolved reconstructed side chains, followed by the same QC; preserve experimental coordinates or justify any exception.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(result,handle,indent=2);handle.write('\n')
    print(json.dumps({'status':result['status'],
        'metrics':runs[run_names[-1]]['metrics'],
        'reconstructed_angle_outliers':[r for r in runs[run_names[-1]]['bond_angle_outliers'] if r['involves_reconstructed_atom']],
        'reconstructed_rotamer_outliers':[r for r in runs[run_names[-1]]['rotamer_outliers'] if r['contains_reconstructed_atoms']]},indent=2))


if __name__ == '__main__':
    main()
