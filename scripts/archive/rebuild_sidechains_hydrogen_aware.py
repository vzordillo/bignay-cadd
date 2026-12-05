"""Select anchored Phenix library rotamers using explicit Reduce/Probe checks.

Only previously reconstructed atoms may move. Distal-only repair anchors on
fixed parent atoms. This modeling protocol does not fit experimental density.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import io
import json
from pathlib import Path
import time

import numpy as np
import iotbx.pdb
from scitbx.array_family import flex
from cctbx.eltbx.van_der_waals_radii import vdw
from mmtbx.monomer_library import server, idealized_aa
from mmtbx.rotamer import rotamer_eval
from mmtbx.validation.clashscore import clashscore, check_and_add_hydrogen
import sys
from rebuild_sidechains import digest, identity, anchor_basis

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from bignay_cadd.structure_qc import audit_reduce_hydrogen_counts


def _hierarchy_to_atoms(hierarchy):
    rows = []
    for chain in hierarchy.only_model().chains():
        for rg in chain.residue_groups():
            ag = rg.only_atom_group()
            resseq_str = rg.resseq.strip()
            icode = rg.icode.strip()
            res_id = f'{resseq_str}{icode}'
            for atom in ag.atoms():
                name = atom.name.strip()
                raw_elem = atom.element.strip()
                element = raw_elem[0].upper() + raw_elem[1:].lower() if len(raw_elem) > 1 else raw_elem.upper()
                rows.append({
                    'chain': chain.id, 'resseq': int(resseq_str), 'resseq_str': resseq_str,
                    'icode': icode, 'res_id': res_id, 'resname': ag.resname.strip(),
                    'name': name, 'element': element, 'is_hydrogen': element in {'H', 'D'},
                    'xyz': np.array(atom.xyz, dtype=float), 'key': (chain.id, res_id, name),
                })
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--preparation-record',type=Path,required=True)
    parser.add_argument('--acceptance-record',type=Path,required=True)
    parser.add_argument('--reference-cif',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    prep=json.loads(args.preparation_record.read_text())
    acceptance=json.loads(args.acceptance_record.read_text())
    added={(r['working_chain'],r['residue'].split(':')[1],n) for r in prep['repair_proposal']['missing_heavy_atoms'] for n in r['atoms']}
    targets=[(r['chain'],str(r['residue'])) for r in acceptance['targets']]
    h=iotbx.pdb.input(file_name=str(args.model)).construct_hierarchy()
    h.atoms().reset_i_seq();atoms=list(h.atoms())
    keys=[identity(a) for a in atoms];index={key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys):raise ValueError('Duplicate atom identities.')
    xyz=np.array(h.atoms().extract_xyz());original_xyz=xyz.copy()
    groups={(c.id,rg.resseq.strip()+rg.icode.strip()):rg.only_atom_group()
            for c in h.only_model().chains() for rg in c.residue_groups()}
    mon=server.server();ideals=idealized_aa.residue_dict();evaluator=rotamer_eval.RotamerEval(mon_lib_srv=mon)
    pools={};pools_record=[]
    for key in targets:
        ag=groups[key];names=[a.name.strip() for a in ag.atoms()]
        moving=[i for i,n in enumerate(names) if (*key,n) in added]
        if not moving:raise ValueError('Target has no reconstructed atoms.')
        if any((*key,n) in added for n in ['N','CA','C','O','CB']):
            raise ValueError('Expected fixed backbone and CB.')
        movable={names[i] for i in moving}
        # All input targets have a contiguous missing distal side chain.
        if 'CG' in movable or any(n in movable for n in ['CG1','CG2','OG','OG1','SG']):
            pivot,previous,plane='CB','CA','N'
        elif 'CD' in movable:
            pivot,previous,plane='CG','CB','CA'
        elif 'CE' in movable or 'NE' in movable:
            pivot,previous,plane='CD','CG','CB'
        else:raise ValueError('Unsupported distal anchor pattern.')
        if any((*key,n) in added for n in [pivot,previous,plane]):
            raise ValueError('An anchor is not experimentally fixed.')
        actual={a.name.strip():np.array(a.xyz) for a in ag.atoms()}
        actual_frame=anchor_basis({'CB':actual[pivot],'CA':actual[previous],'N':actual[plane]})
        ideal=ideals[ag.resname.lower()].only_model().only_chain().only_residue_group().only_atom_group()
        ideal_names=[a.name.strip() for a in ideal.atoms()]
        iterator=mon.rotamer_iterator(comp_id=ag.resname,atom_names=ideal.atoms().extract_name(),
            sites_cart=ideal.atoms().extract_xyz(),fine_sampling=True)
        if iterator is None or iterator.problem_message:raise ValueError('Rotamer library generation failed.')
        seen=set();pool=[]
        for rot,sites in iterator:
            coords={n:np.array(sites[i]) for i,n in enumerate(ideal_names)}
            library_frame=anchor_basis({'CB':coords[pivot],'CA':coords[previous],'N':coords[plane]})
            transform=library_frame@actual_frame.T
            trial=ag.detached_copy()
            for a in trial.atoms():
                n=a.name.strip()
                if n in movable:a.xyz=tuple((coords[n]-coords[pivot])@transform+actual[pivot])
            positions=np.array([a.xyz for a in trial.atoms()])[moving]
            fingerprint=tuple(np.round(positions,5).ravel())
            if fingerprint in seen:continue
            seen.add(fingerprint)
            category=evaluator.evaluate_residue_2(trial)
            if category not in {'Favored','Allowed'}:continue
            score=evaluator.evaluate(ag.resname,evaluator.chi_angles(trial))
            pool.append({'library_rotamer':rot.id,'category':category,'rotamer_score':score,'positions':positions})
        if not pool:raise ValueError(f'No valid anchored library candidate for {key}')
        pools[key]={'indices':np.array([index[(*key,names[i])] for i in moving]),'options':pool}
        pools_record.append({'chain':key[0],'residue':key[1],'resname':ag.resname,
            'anchors':[plane,previous,pivot],'moving_atoms':sorted(movable),'candidate_count':len(pool)})
    # Protein chemical graph for a cheap prescreen before the full all-atom call.
    neighbors=[set() for a in atoms]
    def bond(i,j):neighbors[i].add(j);neighbors[j].add(i)
    for key,ag in groups.items():
        for b in mon.get_comp_comp_id_direct(comp_id=ag.resname).bond_list:
            i=index.get((*key,b.atom_id_1));j=index.get((*key,b.atom_id_2))
            if i is not None and j is not None:bond(i,j)
    for c in h.only_model().chains():
        rs=list(c.residue_groups())
        for a,b in zip(rs,rs[1:]):
            i=index[(c.id,a.resseq.strip()+a.icode.strip(),'C')]
            j=index[(c.id,b.resseq.strip()+b.icode.strip(),'N')]
            if np.linalg.norm(xyz[i]-xyz[j])<1.9:bond(i,j)
    excluded={}
    for i in range(len(atoms)):
        done={i};front={i}
        for step in range(3):
            front={j for k in front for j in neighbors[k]}-done;done.update(front)
        excluded[i]=done
    radii=np.array([vdw.table[a.element.strip().capitalize()] for a in atoms])
    ref=iotbx.pdb.input(file_name=str(args.reference_cif)).construct_hierarchy()
    ra=[a for a in ref.atoms() if a.parent().resname=='KNT' and a.element.strip() not in {'H','D'}]
    if len(ra)!=36:raise ValueError('Expected 36 reference heavy atoms.')
    rx=np.array([a.xyz for a in ra]);rr=np.array([vdw.table[a.element.strip().capitalize()] for a in ra])
    def prescreen(indices,positions):
        d_mat=np.linalg.norm(positions[:,None,:]-xyz[None,:,:],axis=2)
        overlap=radii[indices,None]+radii[None,:]-d_mat
        for row,i in enumerate(indices):
            overlap[row,list(excluded[int(i)])]=-np.inf
            d_mat[row,list(excluded[int(i)])]=np.inf
        ref_d=np.linalg.norm(positions[:,None,:]-rx[None,:,:],axis=2)
        reference_overlap=radii[indices,None]+rr[None,:]-ref_d
        excess=np.maximum(np.r_[overlap.ravel(),reference_overlap.ravel()]-0.4,0)
        min_d=float(min(d_mat.min(),ref_d.min()))
        return int(np.count_nonzero(excess)),float(excess@excess),min_d
    def all_atom_check(key,indices,positions):
        trial_xyz=xyz.copy();trial_xyz[indices]=positions
        trial=h.deep_copy();trial.atoms().set_xyz(flex.vec3_double(trial_xyz.tolist()))
        validation=clashscore(pdb_hierarchy=trial,keep_hydrogens=False,do_flips=False,
            nuclear=False,verbose=False,out=io.StringIO())
        rows=json.loads(validation.as_JSON())['flat_results']
        local=[r for r in rows if (r['chain_id'].strip(),r['resseq'].strip()+r['icode'].strip())==key
               or (r['target_chain_id'].strip(),r['target_resseq'].strip()+r['target_icode'].strip())==key]
        h_text,_=check_and_add_hydrogen(pdb_hierarchy=trial.deep_copy(),keep_hydrogens=False,do_flips=False,log=io.StringIO())
        h_hier=iotbx.pdb.input(lines=h_text,source_info='reduce_check').construct_hierarchy()
        h_audit=audit_reduce_hydrogen_counts(_hierarchy_to_atoms(h_hier))
        local_missing_h=sum(1 for row in h_audit['anomalies'] if (row['chain'],row['residue'])==key)
        return {'local_clashes':local,'count':len(local),'global_clashscore':validation.get_clashscore(),
                'squared_overlap':sum(float(r['overlap'])**2 for r in local),
                'local_missing_h_residues':local_missing_h,'total_h_anomalies':h_audit['anomaly_count']}
    history=[];selected={};call_count=0
    for step in range(3):
        changed=0;pass_records=[]
        for key in targets:
            data=pools[key]
            pre_cache={i:prescreen(data['indices'],opt['positions']) for i,opt in enumerate(data['options'])}
            ordering=sorted(range(len(data['options'])),key=lambda i:(
                pre_cache[i][0],pre_cache[i][1],0 if pre_cache[i][2]>=2.5 else 1,
                0 if data['options'][i]['category']=='Favored' else 1,
                -data['options'][i]['rotamer_score'],i))
            evaluations=[];best=None
            for i in ordering:
                option=data['options'][i]
                pre=pre_cache[i]
                check=all_atom_check(key,data['indices'],option['positions']);call_count+=1
                heavy_bad=0 if (pre[0]==0 and pre[2]>=2.5) else 1
                ranking=(heavy_bad,pre[0],pre[1],check['local_missing_h_residues'],
                    check['count'],check['squared_overlap'],
                    0 if option['category']=='Favored' else 1,-option['rotamer_score'],i)
                evaluations.append({'candidate_index':i,'library_rotamer':option['library_rotamer'],
                    'category':option['category'],'rotamer_score':option['rotamer_score'],
                    'prescreen_overlap_count':pre[0],'prescreen_excess_squared':pre[1],
                    'prescreen_min_distance':pre[2],**check})
                if best is None or ranking<best[0]:best=(ranking,i,check)
                if heavy_bad==0 and check['local_missing_h_residues']==0 and check['count']==0:break
            _,chosen,check=best;option=data['options'][chosen]
            if selected.get(key)!=chosen:changed+=1
            selected[key]=chosen;xyz[data['indices']]=option['positions']
            pass_records.append({'chain':key[0],'residue':key[1],'selected_candidate':chosen,
                'library_rotamer':option['library_rotamer'],'category':option['category'],
                'evaluations':evaluations,'selected_local_clashes':check['local_clashes']})
            print(f"pass {step+1} {key}: {len(evaluations)} candidates checked; {check['count']} local clashes",flush=True)
        history.append({'pass':step+1,'changed_selections':changed,'residues':pass_records})
        if changed==0:break
    movable_indices={int(i) for p in pools.values() for i in p['indices']}
    fixed=[i for i in range(len(atoms)) if i not in movable_indices]
    if not np.array_equal(xyz[fixed],original_xyz[fixed]):raise ValueError('Unselected atom moved.')
    h.atoms().set_xyz(flex.vec3_double(xyz.tolist()))
    candidate=output/'candidate.pdb';h.write_pdb_file(file_name=str(candidate),append_end=True)
    saved=iotbx.pdb.input(file_name=str(candidate)).construct_hierarchy()
    saved_map={identity(a):np.array(a.xyz) for a in saved.atoms()}
    if set(saved_map)!=set(index):raise ValueError('PDB atom identities changed.')
    if any(not np.array_equal(saved_map[keys[i]],original_xyz[i]) for i in fixed):
        raise ValueError('Frozen coordinates changed during serialization.')
    report={'schema_version':1,'recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'status':'rebuilt_candidate_pending_independent_qc','input':str(args.model),'input_sha256':digest(args.model),
        'candidate':str(candidate),'candidate_sha256':digest(candidate),'script_sha256':digest(Path(__file__)),
        'anchor_helper_sha256':digest(Path(__file__).with_name('rebuild_sidechains.py')),
        'preparation_record':str(args.preparation_record),'preparation_sha256':digest(args.preparation_record),
        'acceptance_record':str(args.acceptance_record),'acceptance_sha256':digest(args.acceptance_record),
        'reference_cif':str(args.reference_cif),'reference_sha256':digest(args.reference_cif),
        'method':'Ideal Phenix library side chains anchored on the last fixed parent atoms; fine-sampled rotamers; full Reduce/Probe candidate checks.',
        'hydrogen_policy':{'keep_hydrogens':False,'do_flips':False,'nuclear':False},
        'selection_policy':'Heavy-atom-prescreen order, then first non-outlier candidate with zero target-residue all-atom clashes and zero prescreen serious overlaps; otherwise lowest local clash count/overlap, rotamer class/score. Up to three deterministic sweeps.',
        'limitations':['No density fitting or physical affinity inference.','QC-generated hydrogens do not establish final physiological protonation.','Independent complete-model QC remains required.'],
        'rebuilt_atom_count':len(movable_indices),'experimental_atoms_moved':0,'unselected_atoms_moved':0,
        'atom_count':len(atoms),'pools':pools_record,'all_atom_evaluations':call_count,
        'selection_passes':history,'elapsed_seconds':time.monotonic()-start}
    (output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'candidate':str(candidate),'rebuilt_atom_count':len(movable_indices),
        'all_atom_evaluations':call_count,'elapsed_seconds':report['elapsed_seconds']},indent=2))


if __name__=='__main__':main()
