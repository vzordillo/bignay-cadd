"""Explicitly sample Phenix library rotamers for incomplete side chains.

Run with phenix.python. Only recorded reconstructed atoms may move. Candidate
ranking uses a declared heavy-atom steric heuristic; independent MolProbity QC
is required and library screening is not a physical energy calculation.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import iotbx.pdb
from scitbx.array_family import flex
from cctbx.eltbx.van_der_waals_radii import vdw
from mmtbx.monomer_library import server, idealized_aa
from mmtbx.rotamer import rotamer_eval


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(atom):
    group = atom.parent()
    residue = group.parent()
    return (residue.parent().id, residue.resseq.strip()+residue.icode.strip(), atom.name.strip())


def anchor_basis(coordinates):
    cb, ca, n = (coordinates[name] for name in ['CB', 'CA', 'N'])
    first = ca-cb
    first /= np.linalg.norm(first)
    second = n-cb
    second -= np.dot(second,first)*first
    second /= np.linalg.norm(second)
    result = np.column_stack([first, second, np.cross(first,second)])
    if not np.isfinite(result).all() or not np.allclose(result.T@result,np.eye(3),atol=1e-10) or np.linalg.det(result)<0.99999:
        raise ValueError('Invalid local anchor frame.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--preparation-record',type=Path,required=True)
    parser.add_argument('--acceptance-record',type=Path,required=True)
    parser.add_argument('--reference-cif',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    acceptance=json.loads(args.acceptance_record.read_text())
    prep=json.loads(args.preparation_record.read_text())
    added={(r['working_chain'],r['residue'].split(':')[1],name)
           for r in prep['repair_proposal']['missing_heavy_atoms'] for name in r['atoms']}
    targets=[(r['chain'],str(r['residue'])) for r in acceptance['targets']]
    if len(set(targets))!=len(targets):raise ValueError('Duplicate targets.')
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    source_hash=digest(args.model)
    h=iotbx.pdb.input(file_name=str(args.model)).construct_hierarchy()
    h.atoms().reset_i_seq()
    atoms=list(h.atoms());keys=[identity(a) for a in atoms]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate atom identities.')
    indices={k:i for i,k in enumerate(keys)}
    xyz=np.array(h.atoms().extract_xyz());original_xyz=xyz.copy()
    groups={}
    for chain in h.only_model().chains():
        for rg in chain.residue_groups():
            if rg.atom_groups_size()!=1:raise ValueError('Resolve alternate conformations before rebuilding.')
            groups[(chain.id,rg.resseq.strip()+rg.icode.strip())]=rg.only_atom_group()
    mon=server.server();ideals=idealized_aa.residue_dict()
    evaluator=rotamer_eval.RotamerEval(mon_lib_srv=mon,data_version='8000')
    neighbors=[set() for a in atoms]
    def connect(i,j):neighbors[i].add(j);neighbors[j].add(i)
    for key,ag in groups.items():
        comp=mon.get_comp_comp_id_direct(comp_id=ag.resname)
        if comp is None:raise ValueError('Unsupported residue type.')
        for bond in comp.bond_list:
            a=indices.get((*key,bond.atom_id_1));b=indices.get((*key,bond.atom_id_2))
            if a is not None and b is not None:connect(a,b)
    for chain in h.only_model().chains():
        residues=list(chain.residue_groups())
        for left,right in zip(residues,residues[1:]):
            a=indices[(chain.id,left.resseq.strip()+left.icode.strip(),'C')]
            b=indices[(chain.id,right.resseq.strip()+right.icode.strip(),'N')]
            if np.linalg.norm(xyz[a]-xyz[b])<1.9:connect(a,b)
    sulfurs=[i for i,a in enumerate(atoms) if a.parent().resname=='CYS' and a.name.strip()=='SG']
    for j,i in enumerate(sulfurs):
        for k in sulfurs[j+1:]:
            if np.linalg.norm(xyz[i]-xyz[k])<2.3:connect(i,k)
    exclusions={}
    for i in range(len(atoms)):
        excluded={i};front={i}
        for step in range(3):
            front={j for k in front for j in neighbors[k]}-excluded
            excluded.update(front)
        exclusions[i]=excluded
    radii=np.array([vdw.table[a.element.strip().capitalize()] for a in atoms])
    reference=iotbx.pdb.input(file_name=str(args.reference_cif)).construct_hierarchy()
    reference_atoms=[a for a in reference.atoms() if a.parent().resname=='KNT' and a.element.strip() not in {'H','D'}]
    if len(reference_atoms)!=36:raise ValueError('Expected 36 crystal KNT heavy atoms.')
    ref_xyz=np.array([a.xyz for a in reference_atoms])
    ref_radii=np.array([vdw.table[a.element.strip().capitalize()] for a in reference_atoms])
    pools={};pool_record=[]
    for key in targets:
        ag=groups[key]
        local=list(ag.atoms());names=[a.name.strip() for a in local]
        moving=[i for i,name in enumerate(names) if (*key,name) in added]
        if not moving or any((*key,name) in added for name in ['N','CA','C','O','CB']):
            raise ValueError('This protocol requires fixed backbone and CB anchors.')
        if any(name not in {'N','CA','C','O','CB'} and i not in moving for i,name in enumerate(names)):
            raise ValueError('Partially observed distal side chain needs a different protocol.')
        ideal_ag=ideals[ag.resname.lower()].only_model().only_chain().only_residue_group().only_atom_group()
        ideal_xyz={a.name.strip():np.array(a.xyz) for a in ideal_ag.atoms()}
        actual={a.name.strip():np.array(a.xyz) for a in local}
        transform=anchor_basis(ideal_xyz)@anchor_basis(actual).T
        template=ag.detached_copy()
        for atom in template.atoms():
            name=atom.name.strip()
            if (*key,name) in added:
                atom.xyz=tuple((ideal_xyz[name]-ideal_xyz['CB'])@transform+actual['CB'])
        iterator=mon.rotamer_iterator(comp_id=ag.resname,atom_names=template.atoms().extract_name(),
            sites_cart=template.atoms().extract_xyz(),fine_sampling=True)
        if iterator is None or iterator.problem_message:
            raise ValueError('Library rotamer generation failed.')
        pool=[]
        for rot,sites in iterator:
            trial=ag.detached_copy()
            for i,atom in enumerate(trial.atoms()):
                if i in moving:atom.xyz=sites[i]
            category=evaluator.evaluate_residue_2(trial)
            probability=evaluator.evaluate(ag.resname,evaluator.chi_angles(trial))
            if category not in {'Favored','Allowed'}:continue
            positions=np.array([a.xyz for a in trial.atoms()])
            if not np.isfinite(positions).all():raise ValueError('Nonfinite library candidate.')
            pool.append({'name':rot.id,'category':category,'rotamer_score':probability,
                         'frequency':rot.frequency,'angles_degrees':list(rot.angles),
                         'positions':positions[moving]})
        if not pool:raise ValueError(f'No valid library candidates for {key}.')
        pools[key]={'indices':np.array([indices[(*key,names[i])] for i in moving]),'options':pool}
        pool_record.append({'chain':key[0],'residue':key[1],'resname':ag.resname,
            'nonoutlier_library_candidates':len(pool),'moving_atoms':[names[i] for i in moving]})
    def steric_score(moving, positions):
        distances=np.linalg.norm(positions[:,None,:]-xyz[None,:,:],axis=2)
        overlap=radii[moving,None]+radii[None,:]-distances
        for row,i in enumerate(moving):
            overlap[row,list(exclusions[int(i)])]=-np.inf
        ref_overlap=radii[moving,None]+ref_radii[None,:]-np.linalg.norm(positions[:,None,:]-ref_xyz[None,:,:],axis=2)
        all_overlaps=np.concatenate([overlap.ravel(),ref_overlap.ravel()])
        excess=np.maximum(all_overlaps-0.4,0)
        return (int(np.count_nonzero(excess)),float(np.dot(excess,excess)))
    passes=[];selected={}
    for step in range(3):
        changes=0;details=[]
        for key in targets:
            pool=pools[key];ranks=[]
            for i,option in enumerate(pool['options']):
                steric=steric_score(pool['indices'],option['positions'])
                ranks.append((*steric,0 if option['category']=='Favored' else 1,-option['rotamer_score'],i))
            rank=min(ranks);option=pool['options'][rank[-1]]
            if selected.get(key)!=rank[-1]:changes+=1
            selected[key]=rank[-1];xyz[pool['indices']]=option['positions']
            details.append({'chain':key[0],'residue':key[1],'rotamer':option['name'],
                'category':option['category'],'rotamer_score':option['rotamer_score'],
                'steric_severe_pair_count':rank[0],'steric_excess_squared':rank[1],
                'angles_degrees':option['angles_degrees']})
        passes.append({'pass':step+1,'changed_selections':changes,'selections':details})
        if changes==0:break
    moved_indices={int(i) for p in pools.values() for i in p['indices']}
    fixed=[i for i in range(len(atoms)) if i not in moved_indices]
    if not np.array_equal(xyz[fixed],original_xyz[fixed]):raise ValueError('An unselected atom moved.')
    h.atoms().set_xyz(flex.vec3_double(xyz.tolist()))
    candidate=output/'candidate.pdb'
    h.write_pdb_file(file_name=str(candidate),append_end=True)
    saved=iotbx.pdb.input(file_name=str(candidate)).construct_hierarchy()
    saved_map={identity(a):np.array(a.xyz) for a in saved.atoms()}
    if set(saved_map)!=set(indices):raise ValueError('Atom identities changed on serialization.')
    if any(not np.array_equal(saved_map[keys[i]],original_xyz[i]) for i in fixed):
        raise ValueError('Unselected coordinates changed during serialization.')
    if digest(args.model)!=source_hash:raise ValueError('Input changed.')
    report={'schema_version':1,'recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'status':'library_rebuilt_candidate_pending_independent_qc',
        'input':str(args.model),'input_sha256':source_hash,
        'candidate':str(candidate),'candidate_sha256':digest(candidate),
        'acceptance_record':str(args.acceptance_record),'acceptance_sha256':digest(args.acceptance_record),
        'reference_cif':str(args.reference_cif),'reference_sha256':digest(args.reference_cif),
        'script_sha256':digest(Path(__file__)),
        'libraries':{str(Path(module.__file__)):digest(Path(module.__file__)) for module in [idealized_aa,rotamer_eval]},
        'method':'Ideal Phenix residue geometry anchored on experimental N/CA/CB frame; monomer-library fine rotamers; deterministic coordinate-descent selection.',
        'prescreen':{'radii_source':'cctbx.eltbx.van_der_waals_radii.vdw.table','radii_angstrom':dict(zip(sorted({a.element.strip().capitalize() for a in atoms}),[vdw.table[s] for s in sorted({a.element.strip().capitalize() for a in atoms})])),
             'severe_overlap_angstrom':0.4,'excluded_covalent_separation_bonds':3,
             'ranking':['severe pair count','sum squared overlap excess above 0.4 angstrom','favored before allowed','higher rotamer library score','library order'],
             'limitation':'Heavy-atom heuristic, not an all-atom clashscore or calibrated energy. Crystal KNT protects the observed ligand volume.'},
        'atom_count':len(atoms),'rebuilt_atom_count':len(moved_indices),
        'experimental_atoms_moved':0,'unselected_atoms_moved':0,'input_unchanged':True,
        'pool_summary':pool_record,'selection_passes':passes,
        'elapsed_seconds':time.monotonic()-start}
    (output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'rebuilt_atom_count':len(moved_indices),
        'pool_summary':pool_record,'last_pass':passes[-1]},indent=2))


if __name__=='__main__':main()
