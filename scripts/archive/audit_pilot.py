"""Validate cached PubChem pilot properties; retain source-page transcription."""
import csv
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def main():
    output = Path('records/curation/pilot_compounds.csv')
    if output.exists():
        raise FileExistsError(output)
    properties = json.loads(Path('inputs/raw/pubchem/pilot_5_properties.json').read_text())['PropertyTable']['Properties']
    expected = {4887: ('PRA','Pranlukast',106,93,-12.41,-11.40,5,1.193),
                10140: ('GLC','Glycocholic acid',100,87,-14.10,-9.20,8,1.821),
                5280794: ('STI','Stigmasterol',108,95,-12.72,-9.90,8,0.272)}
    if len(properties) != 3 or {p['CID'] for p in properties} != set(expected):
        raise ValueError('Unexpected PubChem CID set.')
    rows = []
    for p in properties:
        code,name,pdf_page,printed_page,ad4,vina,rank,rmsd = expected[p['CID']]
        mol = Chem.MolFromSmiles(p['SMILES'])
        if mol is None or rdMolDescriptors.CalcMolFormula(mol) != p['MolecularFormula']:
            raise ValueError(f'Invalid structure/formula for {code}')
        if Chem.MolToInchiKey(mol) != p['InChIKey']:
            raise ValueError(f'InChIKey mismatch for {code}')
        rows.append({'code':code,'source_name':name,'pubchem_cid':p['CID'],
            'appendix_a_pdf_page':pdf_page,'appendix_a_printed_page':printed_page,
            'formula':p['MolecularFormula'],'mw_pubchem_da':p['MolecularWeight'],
            'smiles':p['SMILES'],'inchikey':p['InChIKey'],'formal_charge':Chem.GetFormalCharge(mol),
            'fragments':len(Chem.GetMolFrags(mol)),
            'unassigned_tetrahedral_centers':sum(label=='?' for _,label in Chem.FindMolChiralCenters(mol,includeUnassigned=True)),
            'historical_ad4_kcal_mol':ad4,'historical_vina_kcal_mol':vina,'historical_rank_sum':rank,
            'historical_reported_rmsd_angstrom':rmsd,'scores_pdf_page':64,'scores_printed_page':51,
            'identity_status':'source CID and cached PubChem structure checked; source drawing and plant provenance not audited'})
    with output.open('x',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Validated {len(rows)} pilot structures; wrote {output}')


if __name__ == '__main__':
    main()
