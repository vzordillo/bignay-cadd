"""Jointly sample two fully reconstructed distal side chains with fixed CBs.

Run with phenix.python. Phenix library rotamers and +/-10 degree local torsion
sampling are ranked using an explicit approximate all-atom overlap prescreen.
Final candidates are tested with regenerated Reduce hydrogens and PROBE.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import io
import itertools
import json
from pathlib import Path
import time
import numpy as np
import iotbx.pdb
from scitbx.array_family import flex
from mmtbx.monomer_library import server
from mmtbx.rotamer.rotamer_eval import RotamerEval
from mmtbx.building import generate_sidechain_clusters
from mmtbx.validation.clashscore import clashscore, check_and_add_hydrogen
from cctbx.eltbx.van_der_waals_radii import vdw
from rebuild_sidechains import digest,identity


def rotate(points,axis_start,axis_end,indices,degrees):
    result=points.copy()
    direction=axis_end-axis_start;direction/=np.linalg.norm(direction)
    theta=np.radians(degrees);v=points[indices]-axis_start
    result[indices]=axis_start+v*np.cos(theta)+np.cross(direction,v)*np.sin(theta)+np.outer(v@direction,direction)*(1-np.cos(theta))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--preparation-record',type=Path,required=True)
    p.add_argument('--acceptance-record',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--max-exact-checks',type=int,default=60)
    a=p.parse_args()
    if a.max_exact_checks<1:p.error('Positive exact-check limit required.')
    output=a.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    acceptance=json.loads(a.acceptance_record.read_text())
    targets=[(r['chain'],str(r['residue'])) for r in acceptance['targets']]
    if len(targets)!=2:raise ValueError('Exactly two residues required.')
    prep=json.loads(a.preparation_record.read_text())
    added={(r['working_chain'],r['residue'].split(':')[1],n) for r in prep['repair_proposal']['missing_heavy_atoms'] for n in r['atoms']}
    heavy=iotbx.pdb.input(file_name=str(a.model)).construct_hierarchy()
    original={identity(atom):np.array(atom.xyz) for atom in heavy.atoms()}
    hs,_=check_and_add_hydrogen(file_name=str(a.model),keep_hydrogens=False,do_flips=False,log=io.StringIO())
    (output/'prescreen-hydrogens.pdb').write_text(hs+'\n')
    h=iotbx.pdb.input(lines=hs,source_info='Reduce prescreen hydrogens').construct_hierarchy()
    h.atoms().reset_i_seq();atoms=list(h.atoms());keys=[identity(atom) for atom in atoms]
    lookup={key:i for i,key in enumerate(keys)}
    if len(keys)!=len(lookup):raise ValueError('Duplicate hydrogenated atom identity.')
    xyz=np.array(h.atoms().extract_xyz())
    groups={(c.id,rg.resseq.strip()+rg.icode.strip()):rg.only_atom_group()
            for c in h.only_model().chains() for rg in c.residue_groups()}
    for atom in atoms:
        if identity(atom) in original and not np.array_equal(np.array(atom.xyz),original[identity(atom)]):
            raise ValueError('Hydrogen addition changed heavy coordinates.')
    mon=server.server();evaluator=RotamerEval(mon_lib_srv=mon)
    pools={};pool_records=[]
    for key in targets:
        ag=groups[key];local=list(ag.atoms());names=[x.name.strip() for x in local]
        heavy_mobile={i for i,x in enumerate(local) if (*key,x.name.strip()) in added}
        if any(x.element.strip() not in {'H','D'} and x.name.strip() not in {'N','CA','C','O','CB'} and i not in heavy_mobile for i,x in enumerate(local)):
            raise ValueError('Only completely unobserved distal side chains are supported.')
        clusters=[cl for cl in generate_sidechain_clusters(ag,mon) if any(i in heavy_mobile for i in cl.atoms_to_rotate)]
        for cl in clusters:
            if any(local[i].element.strip() not in {'H','D'} and i not in heavy_mobile for i in cl.atoms_to_rotate):
                raise ValueError('A torsion would move an experimental heavy atom.')
        mobile=sorted({i for cl in clusters for i in cl.atoms_to_rotate})
        iterator=mon.rotamer_iterator(comp_id=ag.resname,atom_names=ag.atoms().extract_name(),sites_cart=ag.atoms().extract_xyz(),fine_sampling=True)
        if iterator is None or iterator.problem_message:raise ValueError('Rotamer generation failed.')
        options=[];seen=set();library_count=0
        for rot,sites in iterator:
            library_count+=1;base=np.array(sites)
            for offsets in itertools.product([-10.,0.,10.],repeat=len(clusters)):
                trial_xyz=base.copy()
                for cl,angle in zip(clusters,offsets):
                    trial_xyz=rotate(trial_xyz,trial_xyz[cl.axis[0]],trial_xyz[cl.axis[1]],cl.atoms_to_rotate,angle)
                for i,atom in enumerate(local):
                    if atom.element.strip() not in {'H','D'} and i not in heavy_mobile:trial_xyz[i]=atom.xyz
                fingerprint=tuple(np.round(trial_xyz[mobile],5).ravel())
                if fingerprint in seen:continue
                seen.add(fingerprint)
                trial=ag.detached_copy();trial.atoms().set_xyz(flex.vec3_double(trial_xyz.tolist()))
                category=evaluator.evaluate_residue_2(trial)
                if category not in {'Favored','Allowed'}:continue
                value=evaluator.evaluate(ag.resname,evaluator.chi_angles(trial))
                options.append({'library_rotamer':rot.id,'offsets_degrees':list(offsets),
                    'category':category,'rotamer_score':value,'positions':trial_xyz[mobile],
                    'heavy_positions':{names[i]:trial_xyz[i] for i in heavy_mobile}})
        if not options:raise ValueError('No valid candidate for coupled residue.')
        pools[key]={'indices':np.array([lookup[(*key,names[i])] for i in mobile]),'options':options}
        pool_records.append({'chain':key[0],'residue':key[1],'resname':ag.resname,
            'library_count':library_count,'nonoutlier_perturbed_candidates':len(options),
            'heavy_atom_names':[names[i] for i in sorted(heavy_mobile)]})
    neighbors=[set() for _ in atoms]
    def bond(i,j):neighbors[i].add(j);neighbors[j].add(i)
    for key,ag in groups.items():
        for b in mon.get_comp_comp_id_direct(comp_id=ag.resname).bond_list:
            i=lookup.get((*key,b.atom_id_1));j=lookup.get((*key,b.atom_id_2))
            if i is not None and j is not None:bond(i,j)
    for c in h.only_model().chains():
        rs=list(c.residue_groups())
        for left,right in zip(rs,rs[1:]):
            i=lookup[(c.id,left.resseq.strip()+left.icode.strip(),'C')];j=lookup[(c.id,right.resseq.strip()+right.icode.strip(),'N')]
            if np.linalg.norm(xyz[i]-xyz[j])<1.9:bond(i,j)
    indices=np.concatenate([pools[key]['indices'] for key in targets]);moving_set=set(int(i) for i in indices)
    mask=np.ones((len(indices),len(atoms)),dtype=bool)
    for row,i in enumerate(indices):
        excluded={int(i)};front={int(i)}
        for step in range(3):front={j for k in front for j in neighbors[k]}-excluded;excluded.update(front)
        excluded.update(j for j in moving_set if j<int(i))
        mask[row,list(excluded)]=False
    radii=np.array([vdw.table[x.element.strip().capitalize()] for x in atoms])
    rankings=[]
    for pair in itertools.product(*(range(len(pools[key]['options'])) for key in targets)):
        choices=[pools[key]['options'][j] for key,j in zip(targets,pair)]
        positions=np.concatenate([x['positions'] for x in choices])
        trial_xyz=xyz.copy();trial_xyz[indices]=positions
        overlap=radii[indices,None]+radii[None,:]-np.linalg.norm(positions[:,None,:]-trial_xyz[None,:,:],axis=2)
        excess=np.maximum(overlap[mask]-0.4,0)
        rank=(int(np.count_nonzero(excess)),float(excess@excess),
            sum(x['category']=='Allowed' for x in choices),-min(x['rotamer_score'] for x in choices),
            sum(sum(abs(v) for v in x['offsets_degrees']) for x in choices),pair)
        rankings.append(rank)
    rankings.sort();evaluations=[];best=None
    for rank in rankings[:a.max_exact_checks]:
        pair=rank[-1];trial=heavy.deep_copy()
        updates={(*key,name):xyz for key,j in zip(targets,pair) for name,xyz in pools[key]['options'][j]['heavy_positions'].items()}
        for atom in trial.atoms():
            if identity(atom) in updates:atom.xyz=tuple(updates[identity(atom)])
        result=clashscore(pdb_hierarchy=trial,keep_hydrogens=False,do_flips=False,nuclear=False,verbose=False,out=io.StringIO())
        rows=json.loads(result.as_JSON())['flat_results']
        local=[r for r in rows if (r['chain_id'].strip(),r['resseq'].strip()) in targets or (r['target_chain_id'].strip(),r['target_resseq'].strip()) in targets]
        item={'candidate_indices':list(pair),'prescreen_pair_count':rank[0],'prescreen_excess_squared':rank[1],
              'exact_local_clashes':local,'exact_local_clash_count':len(local),'global_clashscore':result.get_clashscore(),
              'rotamers':[{k:v for k,v in pools[key]['options'][j].items() if k not in {'positions','heavy_positions'}} for key,j in zip(targets,pair)]}
        evaluations.append(item)
        exact_rank=(len(local),sum(float(r['overlap'])**2 for r in local),rank)
        if best is None or exact_rank<best[0]:best=(exact_rank,trial,item)
        print(f"joint check {len(evaluations)}: {len(local)} local clashes",flush=True)
        if not local:break
    _,candidate_h,selected=best
    candidate=output/'candidate.pdb';candidate_h.write_pdb_file(file_name=str(candidate),append_end=True)
    saved=iotbx.pdb.input(file_name=str(candidate)).construct_hierarchy()
    saved_map={identity(atom):np.array(atom.xyz) for atom in saved.atoms()}
    if set(saved_map)!=set(original):raise ValueError('Candidate atom identities changed.')
    allowed={k for k in added if k[:2] in targets}
    if any(not np.array_equal(saved_map[k],original[k]) for k in original if k not in allowed):
        raise ValueError('Unselected heavy coordinate changed.')
    record={'schema_version':1,'recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'status':'coupled_candidate_pending_independent_qc','input':str(a.model),'input_sha256':digest(a.model),
        'candidate':str(candidate),'candidate_sha256':digest(candidate),'script_sha256':digest(Path(__file__)),
        'acceptance_record':str(a.acceptance_record),'acceptance_sha256':digest(a.acceptance_record),
        'experimental_atoms_moved':0,'unselected_atoms_moved':0,'rebuilt_atom_count':len(allowed),
        'method':'Joint Phenix rotamer enumeration with +/-10 degree local torsion offsets, approximate all-atom overlap ordering, then exact regenerated-Reduce/Probe checks.',
        'offsets_degrees':[-10,0,10],'max_exact_checks':a.max_exact_checks,
        'prescreen_radii_source':'cctbx.eltbx.van_der_waals_radii.vdw.table',
        'prescreen_excluded_covalent_separation_bonds':3,
        'hydrogen_policy':{'keep_hydrogens':False,'do_flips':False,'nuclear':False},
        'scope':'Prepared output remains heavy atoms only; screening hydrogens are saved separately and are not final protonation.',
        'pools':pool_records,'joint_combinations':len(rankings),'exact_evaluations':evaluations,'selected':selected,
        'elapsed_seconds':time.monotonic()-start}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'candidate':str(candidate),'joint_combinations':len(rankings),
        'exact_evaluations':len(evaluations),'selected_clashes':selected['exact_local_clash_count']},indent=2))


if __name__=='__main__':main()
