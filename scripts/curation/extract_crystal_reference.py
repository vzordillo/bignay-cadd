"""Extract crystal KNT using CCD bonds, preserving deposited atom coordinates.

Run from the repository root. This is acquisition/inspection, not receptor preparation.
"""
import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem


def main():
    """Execute the command-line workflow entry point."""
    source = Path('inputs/raw/6rz4/6RZ4.cif')
    dictionary = Path('inputs/raw/6rz4/KNT.cif')
    destination = Path('inputs/reference/6rz4/knt_crystal.sdf')
    record = Path('records/validation/receptor_6rz4_reference.json')
    if destination.exists() or record.exists():
        raise FileExistsError('Reference output exists; preserve prior evidence.')
    block = gemmi.cif.read_file(str(source)).sole_block()
    structure = gemmi.make_structure_from_block(block)
    matches = [(chain, residue) for chain in structure[0] for residue in chain if residue.name == 'KNT']
    if len(structure) != 1 or len(matches) != 1:
        raise ValueError('Expected one model and one KNT residue; explicit selection required.')
    chain, residue = matches[0]
    atoms = list(residue)
    names = [a.name for a in atoms]
    if len(set(names)) != len(names) or any(a.altloc != '\x00' for a in atoms):
        raise ValueError('Duplicate atom names or alternate conformations require explicit selection.')
    ccd = gemmi.cif.read_file(str(dictionary)).sole_block()
    atom_rows = list(ccd.find(['_chem_comp_atom.atom_id', '_chem_comp_atom.type_symbol', '_chem_comp_atom.charge']))
    heavy = {row[0]: row for row in atom_rows if row[1] != 'H'}
    if set(names) != set(heavy):
        raise ValueError('Crystal/CCD heavy-atom sets differ.')
    molecule = Chem.RWMol()
    index = {}
    for atom in atoms:
        row = heavy[atom.name]
        rd_atom = Chem.Atom(row[1])
        rd_atom.SetFormalCharge(int(row[2]))
        rd_atom.SetProp('ccd_atom_name', atom.name)
        index[atom.name] = molecule.AddAtom(rd_atom)
    orders = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE, 'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}
    for row in ccd.find(['_chem_comp_bond.atom_id_1', '_chem_comp_bond.atom_id_2', '_chem_comp_bond.value_order']):
        if row[0] in index and row[1] in index:
            molecule.AddBond(index[row[0]], index[row[1]], orders[row[2]])
    molecule = molecule.GetMol()
    Chem.SanitizeMol(molecule)
    coordinates = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms])
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite crystal coordinates.')
    conf = Chem.Conformer(len(atoms))
    for i, xyz in enumerate(coordinates):
        conf.SetAtomPosition(i, xyz.tolist())
    molecule.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(molecule)
    molecule.SetProp('_Name', '6RZ4 KNT crystal; model 1 chain A auth residue 2001')
    molecule.SetProp('ccd_atom_names_in_order', json.dumps(names))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Chem.SDWriter(str(destination)) as writer:
        writer.write(molecule)
    roundtrip = Chem.SDMolSupplier(str(destination), removeHs=False)[0]
    if roundtrip is None or roundtrip.GetNumAtoms() != len(atoms):
        raise ValueError('SDF roundtrip failed.')
    error = float(np.abs(roundtrip.GetConformer().GetPositions() - coordinates).max())
    if error > 0.0001:
        raise ValueError('SDF coordinates changed beyond serialization precision.')
    center = np.array([40.092, 28.287, 57.099])
    report = {
        'schema_version': 1, 'status': 'reference_extracted; receptor_not_prepared',
        'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [source, dictionary]},
        'output': str(destination), 'output_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'revision_dates': list(block.find_values('_pdbx_audit_revision_history.revision_date')),
        'resolution_angstrom': structure.resolution,
        'author_chain': chain.name, 'author_residue': str(residue.seqid), 'component': 'KNT',
        'heavy_atoms': len(atoms), 'atom_names_in_sdf_order': names,
        'smiles_from_ccd_graph': Chem.MolToSmiles(molecule),
        'coordinate_max_absolute_error_angstrom': error,
        'bounds_angstrom': {'min': coordinates.min(axis=0).tolist(), 'max': coordinates.max(axis=0).tolist()},
        'historical_box_provisional': {'center_angstrom': center.tolist(), 'full_lengths_angstrom': [30,30,30],
            'all_reference_heavy_atoms_inside': bool((np.abs(coordinates-center) <= 15).all())},
        'atoms': [{'name': a.name, 'occupancy': a.occ, 'b_iso_angstrom_squared': a.b_iso} for a in atoms],
        'limitations': ['CCD protonation retained; not a physiological microstate assignment.',
                         'Reference SDF is separate from generated docking starting conformers.',
                         'No receptor preparation or local MolProbity calculation performed.'],
    }
    record.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['heavy_atoms','coordinate_max_absolute_error_angstrom','historical_box_provisional']}, indent=2))


if __name__ == '__main__':
    main()
