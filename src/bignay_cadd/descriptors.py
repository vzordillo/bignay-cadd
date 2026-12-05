"""RDKit physicochemical descriptors, drug-likeness rules, PAINS/BRENK alerts, SA_Score, and scaffolds."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from rdkit.Chem import rdFingerprintGenerator

    _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except (ImportError, AttributeError):
    _MORGAN_GEN = None
    from rdkit.Chem import AllChem


DESCRIPTOR_METHOD_METADATA: dict[str, Any] = {
    "implementation": "rdkit_descriptors_contrib_sascore_v1",
    "admet_ml_status": "not_run_locally_pending_optional_tool_approval",
    "pains_catalog": "FilterCatalogParams.FilterCatalogs.PAINS",
    "brenk_catalog": "FilterCatalogParams.FilterCatalogs.BRENK",
    "morgan_fingerprint": {"type": "Morgan", "radius": 2, "fpSize": 2048},
    "rules": {
        "lipinski_ro5": "MW<=500, cLogP<=5, HBD<=5, HBA<=10 (pass allows <=1 violation)",
        "veber": "RotBonds<=10 and TPSA<=140 A^2",
        "egan": "TPSA<=131.6 A^2 and cLogP<=5.88",
        "ghose": "160<=MW<=480, -0.4<=cLogP<=5.6, 40<=MR<=130, 20<=NumAtomsWithH<=70",
        "muegge": "200<=MW<=600, -2<=cLogP<=5, TPSA<=150, Rings<=7, Carbons>4, Heteroatoms>1, RotBonds<=15, HBD<=5, HBA<=10",
    },
}


def _load_sascorer() -> Any:
    """Dynamically load RDKit Contrib SA_Score module from RDConfig.RDContribDir."""
    sa_path = Path(RDConfig.RDContribDir) / "SA_Score" / "sascorer.py"
    if not sa_path.is_file():
        raise FileNotFoundError(f"RDKit SA_Score module not found at {sa_path}")
    spec = importlib.util.spec_from_file_location("rdkit_contrib_sascorer", sa_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {sa_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SASCORER = _load_sascorer()


def _build_filter_catalog(catalog_enum: Any) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(catalog_enum)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG = _build_filter_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CATALOG = _build_filter_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)


def get_catalog_sizes() -> dict[str, int]:
    """Return loaded entry counts for PAINS and BRENK FilterCatalogs."""
    return {
        "pains_entries": int(_PAINS_CATALOG.GetNumEntries()),
        "brenk_entries": int(_BRENK_CATALOG.GetNumEntries()),
    }


def _morgan_fp(mol: Chem.Mol) -> Any:
    if _MORGAN_GEN is not None:
        return _MORGAN_GEN.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def compute_compound_descriptors(
    smiles: str,
    *,
    reference_pra_mol: Chem.Mol | None = None,
) -> dict[str, Any]:
    """Compute physicochemical properties, drug-likeness rules, alerts, SA score, and scaffolds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES in descriptor pipeline: {smiles}")

    mw = float(Descriptors.MolWt(mol))
    exact_mass = float(Descriptors.ExactMolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot_bonds = int(Lipinski.NumRotatableBonds(mol))
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    aliph_rings = int(rdMolDescriptors.CalcNumAliphaticRings(mol))
    ring_count = int(rdMolDescriptors.CalcNumRings(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    mol_mr = float(Crippen.MolMR(mol))
    total_atoms_with_h = int(Chem.AddHs(mol).GetNumAtoms())
    carbon_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    heteroatom_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in {1, 6})
    formal_charge = int(Chem.GetFormalCharge(mol))

    qed_score = float(QED.qed(mol))
    sa_score = float(_SASCORER.calculateScore(mol))

    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    murcko_smiles = Chem.MolToSmiles(scaffold_mol, isomericSmiles=True) if scaffold_mol.GetNumAtoms() > 0 else ""
    if murcko_smiles:
        generic_mol = MurckoScaffold.MakeScaffoldGeneric(scaffold_mol)
        murcko_generic_smiles = Chem.MolToSmiles(generic_mol, isomericSmiles=False)
    else:
        murcko_generic_smiles = ""

    pains_matches = [entry.GetDescription() for entry in _PAINS_CATALOG.GetMatches(mol)]
    brenk_matches = [entry.GetDescription() for entry in _BRENK_CATALOG.GetMatches(mol)]

    lipinski_violations = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    lipinski_pass = lipinski_violations <= 1
    lipinski_strict_pass = lipinski_violations == 0
    veber_pass = rot_bonds <= 10 and tpsa <= 140.0
    egan_pass = tpsa <= 131.6 and clogp <= 5.88
    ghose_pass = (
        160.0 <= mw <= 480.0
        and -0.4 <= clogp <= 5.6
        and 40.0 <= mol_mr <= 130.0
        and 20 <= total_atoms_with_h <= 70
    )
    muegge_pass = (
        200.0 <= mw <= 600.0
        and -2.0 <= clogp <= 5.0
        and tpsa <= 150.0
        and ring_count <= 7
        and carbon_count > 4
        and heteroatom_count > 1
        and rot_bonds <= 15
        and hbd <= 5
        and hba <= 10
    )

    morgan_vs_pra = None
    if reference_pra_mol is not None:
        fp_mol = _morgan_fp(mol)
        fp_pra = _morgan_fp(reference_pra_mol)
        morgan_vs_pra = float(DataStructs.TanimotoSimilarity(fp_mol, fp_pra))

    return {
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "formal_charge_parent": formal_charge,
        "mw_rdkit_da": round(mw, 4),
        "exact_mass_da": round(exact_mass, 4),
        "clogp": round(clogp, 4),
        "tpsa_angstrom2": round(tpsa, 4),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rot_bonds,
        "heavy_atoms": heavy_atoms,
        "total_atoms_with_h": total_atoms_with_h,
        "carbon_count": carbon_count,
        "heteroatom_count": heteroatom_count,
        "aromatic_rings": arom_rings,
        "aliphatic_rings": aliph_rings,
        "ring_count": ring_count,
        "fsp3": round(fsp3, 4),
        "molar_refractivity": round(mol_mr, 4),
        "qed": round(qed_score, 4),
        "sa_score": round(sa_score, 4),
        "murcko_scaffold_smiles": murcko_smiles,
        "murcko_generic_scaffold_smiles": murcko_generic_smiles,
        "pains_alert_count": len(pains_matches),
        "pains_alerts": "; ".join(pains_matches),
        "brenk_alert_count": len(brenk_matches),
        "brenk_alerts": "; ".join(brenk_matches),
        "medchem_clean_no_pains_brenk": len(pains_matches) == 0 and len(brenk_matches) == 0,
        "lipinski_violations": lipinski_violations,
        "lipinski_pass": lipinski_pass,
        "lipinski_strict_pass": lipinski_strict_pass,
        "veber_pass": veber_pass,
        "egan_pass": egan_pass,
        "ghose_pass": ghose_pass,
        "muegge_pass": muegge_pass,
        "morgan_tanimoto_to_pra": round(morgan_vs_pra, 4) if morgan_vs_pra is not None else None,
    }
