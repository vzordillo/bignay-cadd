import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import platform
    import sys

    return mo, platform, sys


@app.cell
def _(mo, platform, sys):
    mo.md(f"""# Environment inspection

    Python: {sys.version.split()[0]}  
    Architecture: {platform.machine()}  
    Platform: {platform.platform()}

    Run `python scripts/check_environment.py --output records/environment-current.json`
    for isolated package checks. This notebook does not install software or launch docking.
    """)


@app.cell
def _():
    from pathlib import Path
    from collections import Counter
    import gemmi

    structure = gemmi.read_structure(str(Path("inputs/raw/6rz4/6RZ4.cif")))

    summary = {
        "structure": structure.name,
        "models": len(structure),
        "resolution_angstrom": structure.resolution,
        "chains": {
        chain.name: dict(Counter(residue.name for residue in chain))
        for chain in structure[0]
        },
    }

    summary
    return Path, gemmi, structure


@app.cell
def _(structure):
    nonprotein_residues = [
        {
            "chain": chain.name,
            "residue_name": residue.name,
            "author_residue_id": str(residue.seqid),
            "modeled_atoms": len(residue),
        }
        for chain in structure[0]
        for residue in chain
        if residue.name in {"KNT", "NA", "OLC", "OLA", "HOH"}
    ]

    nonprotein_residues


@app.cell
def _(structure):
    _knt_atoms = [
        atom
        for chain in structure[0]
        for residue in chain
        if residue.name == "KNT"
        for atom in residue
        if not atom.element.is_hydrogen
    ]

    component_distances = sorted(
        [
            {
                "component": residue.name,
                "residue_id": f"{chain.name}:{residue.seqid}",
                "closest_distance_to_KNT_angstrom": round(
                    min(
                        atom.pos.dist(reference_atom.pos)
                        for atom in residue
                        if not atom.element.is_hydrogen
                        for reference_atom in _knt_atoms
                    ),
                    2,
                ),
            }
            for chain in structure[0]
            for residue in chain
            if residue.name in {"NA", "OLC", "OLA", "HOH"}
        ],
        key=lambda row: row["closest_distance_to_KNT_angstrom"],
    )

    component_distances


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Initial inspection of nonprotein components

    Distances were calculated between modeled heavy atoms in the deposited
    6RZ4 coordinates, without structural modification.

    - Waters A:2102, A:2106, and A:2111 are respectively 2.70, 2.79,
      and 3.00 Å from the nearest pranlukast heavy atom.
    - OLC A:2009 is 4.53 Å from the nearest pranlukast heavy atom.
    - Sodium A:2002 is 14.32 Å from the nearest pranlukast heavy atom.

    These are proximity measurements, not confirmed chemical interactions.
    Water, ion, and other component retention decisions remain unresolved.
    """)


@app.cell
def _(structure):
    _water_contacts = []

    for _chain in structure[0]:
        for _water in _chain:
            if _water.name == "HOH" and _water.seqid.num in {2102, 2106, 2111}:
                for _protein_chain in structure[0]:
                    for _residue in _protein_chain:
                        if _residue.het_flag != "A":
                            continue

                        for _atom in _residue:
                            if _atom.element.is_hydrogen:
                                continue

                            _distance = min(
                                _atom.pos.dist(_water_atom.pos)
                                for _water_atom in _water
                                if not _water_atom.element.is_hydrogen
                            )

                            if _distance <= 3.5:
                                _water_contacts.append({
                                    "water": f"{_chain.name}:{_water.seqid}",
                                    "protein_residue": (
                                        f"{_protein_chain.name}:"
                                        f"{_residue.name}:{_residue.seqid}"
                                    ),
                                    "atom": _atom.name,
                                    "element": _atom.element.name,
                                    "distance_angstrom": round(_distance, 2),
                                })

    water_protein_contacts = sorted(
        _water_contacts,
        key=lambda row: (row["water"], row["distance_angstrom"]),
    )

    water_protein_contacts


@app.cell
def _(structure):
    water_ligand_contacts = []

    for _chain in structure[0]:
        for _water in _chain:
            if _water.name == "HOH" and _water.seqid.num in {2102, 2106, 2111}:
                for _ligand_chain in structure[0]:
                    for _ligand in _ligand_chain:
                        if _ligand.name != "KNT":
                            continue

                        for _atom in _ligand:
                            if _atom.element.is_hydrogen:
                                continue

                            _distance = min(
                                _atom.pos.dist(_water_atom.pos)
                                for _water_atom in _water
                                if not _water_atom.element.is_hydrogen
                            )

                            if _distance <= 3.5:
                                water_ligand_contacts.append({
                                    "water": f"{_chain.name}:{_water.seqid}",
                                    "ligand_atom": _atom.name,
                                    "element": _atom.element.name,
                                    "distance_angstrom": round(_distance, 2),
                                })

    water_ligand_contacts.sort(
        key=lambda row: (row["water"], row["distance_angstrom"])
    )

    water_ligand_contacts


@app.cell
def _(structure):
    water_ligand_quality = [
        {
            "residue": f"{_chain.name}:{_residue.name}:{_residue.seqid}",
            "atom": _atom.name,
            "occupancy": round(_atom.occ, 2),
            "b_factor_angstrom_squared": round(_atom.b_iso, 2),
        }
        for _chain in structure[0]
        for _residue in _chain
        if (
            _residue.name == "KNT"
            or (
                _residue.name == "HOH"
                and _residue.seqid.num in {2102, 2106, 2111}
            )
        )
        for _atom in _residue
    ]

    water_ligand_quality


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Preliminary assessment of nearby waters

    Waters A:2102, A:2106, and A:2111 have modeled occupancy 1.0
    and B-factors of 22.14, 14.75, and 20.37 Å², respectively.

    A:2106 and A:2111 have nearby ligand and protein polar atoms,
    making them candidates for water-mediated contacts. A:2102
    contacts ligand O1 but has no protein heavy-atom contacts within
    the selected 3.5 Å cutoff.

    Hydrogen bonding and retention remain unresolved pending geometry,
    local density, and surrounding-environment inspection. No waters
    have been removed.
    """)


@app.cell
def _(gemmi):
    _cif_block = gemmi.cif.read_file(
        "inputs/raw/6rz4/6RZ4.cif"
    ).sole_block()

    sequence_mapping = [
        {
            "chain": _row[0],
            "database_accession": _row[1],
            "author_residue_start": _row[2],
            "author_residue_end": _row[3],
            "database_residue_start": _row[4],
            "database_residue_end": _row[5],
        }
        for _row in _cif_block.find([
            "_struct_ref_seq.pdbx_strand_id",
            "_struct_ref_seq.pdbx_db_accession",
            "_struct_ref_seq.pdbx_auth_seq_align_beg",
            "_struct_ref_seq.pdbx_auth_seq_align_end",
            "_struct_ref_seq.db_align_beg",
            "_struct_ref_seq.db_align_end",
        ])
    ]

    sequence_mapping


@app.cell
def _(structure):
    junction_residues = [
        {
            "chain": _chain.name,
            "residue": _residue.name,
            "author_residue_id": str(_residue.seqid),
        }
        for _chain in structure[0]
        for _residue in _chain
        if _residue.het_flag == "A"
        and (
            210 <= _residue.seqid.num <= 240
            or 995 <= _residue.seqid.num <= 1010
            or 1095 <= _residue.seqid.num <= 1110
        )
    ]

    junction_residues


@app.cell
def _(structure):
    _junction_pairs = [
        (222, 1000),
        (1000, 1001),
        (1105, 1106),
        (1106, 225),
        (222, 225),  # endpoints if fusion and linkers were removed
    ]

    _backbone_residues = {
        _residue.seqid.num: _residue
        for _chain in structure[0]
        if _chain.name == "A"
        for _residue in _chain
        if _residue.het_flag == "A"
        and not _residue.seqid.icode.strip()
    }

    junction_distances = []

    for _left_id, _right_id in _junction_pairs:
        _left = _backbone_residues[_left_id]
        _right = _backbone_residues[_right_id]
        _carbon = next(_a for _a in _left if _a.name == "C")
        _nitrogen = next(_a for _a in _right if _a.name == "N")

        junction_distances.append({
            "connection": f"A:{_left_id} C → A:{_right_id} N",
            "distance_angstrom": round(
                _carbon.pos.dist(_nitrogen.pos), 3
            ),
        })

    junction_distances


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Fusion junction inspection

    The modeled backbone connections from Lys222 through Ser1000 into
    the fusion, and from Tyr1105 to Leu1106, have C–N distances of
    approximately 1.35 Å.

    Leu1106 C to Leu225 N is 10.931 Å, indicating a break in the
    modeled backbone. The cause remains to be checked against the
    deposited sequence and unobserved-residue annotations.

    Removing the fusion and linkers would leave Lys222 C and Leu225 N
    10.783 Å apart. No artificial bond or loop reconstruction will be
    introduced without an explicit preparation decision.
    """)


@app.cell
def _(gemmi):
    _missing_block = gemmi.cif.read_file(
        "inputs/raw/6rz4/6RZ4.cif"
    ).sole_block()

    unobserved_residues = [
        {
            "chain": _row[0],
            "residue": _row[1],
            "author_residue_id": _row[2],
            "label_sequence_id": _row[3],
            "occupancy_flag": _row[4],
        }
        for _row in _missing_block.find([
            "_pdbx_unobs_or_zero_occ_residues.auth_asym_id",
            "_pdbx_unobs_or_zero_occ_residues.auth_comp_id",
            "_pdbx_unobs_or_zero_occ_residues.auth_seq_id",
            "_pdbx_unobs_or_zero_occ_residues.label_seq_id",
            "_pdbx_unobs_or_zero_occ_residues.occupancy_flag",
        ])
    ]

    unobserved_residues


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Unobserved residues

    The deposition lists 28 unobserved residues:
    13 at the N-terminal region, four at the fusion–receptor junction,
    and 11 at the C-terminal region.

    The junction sequence includes Leu1106–Ser1107–Gly1108–Lys223–
    Asn224–Leu225. The four intervening residues are unobserved,
    explaining the measured gap between Leu1106 and Leu225.

    Lys223 and Asn224 are present in the deposited construct sequence
    but have no modeled coordinates. No missing residues have been rebuilt.
    """)


@app.cell
def _(mo, structure):
    import py3Dmol

    _viewer = py3Dmol.view(width=800, height=550)
    _viewer.addModel(structure.make_pdb_string(), "pdb")

    # Protein in gray; fusion and modeled linkers in orange.
    _viewer.setStyle(
        {"chain": "A"},
        {"cartoon": {"color": "lightgray"}},
    )
    _viewer.setStyle(
        {"chain": "A", "resi": list(range(1000, 1107))},
        {"cartoon": {"color": "orange"}},
    )

    # Crystal pranlukast in green.
    _viewer.setStyle(
        {"resn": "KNT"},
        {"stick": {"colorscheme": "greenCarbon"}},
    )

    # Mark the receptor residues on either side of the insertion.
    _viewer.addStyle(
        {"chain": "A", "resi": [222, 225]},
        {"stick": {"colorscheme": "magentaCarbon"}},
    )

    _viewer.setBackgroundColor("white")
    _viewer.zoomTo({"resn": "KNT"})
    _viewer.zoom(0.7)

    mo.iframe(_viewer._make_html(), height=570)
    return (py3Dmol,)


@app.cell
def _(structure):
    _fusion_atoms = [
        _atom
        for _chain in structure[0]
        if _chain.name == "A"
        for _residue in _chain
        if _residue.het_flag == "A"
        and 1000 <= _residue.seqid.num <= 1106
        for _atom in _residue
        if not _atom.element.is_hydrogen
    ]

    _ligand_atoms = [
        _atom
        for _chain in structure[0]
        for _residue in _chain
        if _residue.name == "KNT"
        for _atom in _residue
        if not _atom.element.is_hydrogen
    ]

    fusion_ligand_distance_angstrom = round(
        min(
            _fusion_atom.pos.dist(_ligand_atom.pos)
            for _fusion_atom in _fusion_atoms
            for _ligand_atom in _ligand_atoms
        ),
        2,
    )

    fusion_ligand_distance_angstrom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Fusion proximity to the reference ligand

    The minimum heavy-atom distance between crystal pranlukast and
    the modeled fusion/linker selection (author residues 1000–1106)
    is 33.39 Å.

    This selection does not directly border the reference ligand.
    Fusion removal remains a preparation choice and would leave the
    previously documented receptor backbone gap.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Proposed receptor preparation

    Status: proposed; no structure has been modified.

    Shared requirements:
    - Preserve the deposited structure and crystal KNT reference.
    - Preserve receptor coordinates and author residue identifiers.
    - Document missing residues and backbone breaks.
    - Check missing heavy atoms, alternate conformations, and protonation
      before generating PDBQT.

    Historical-comparison model:
    - Remove KNT, waters, ions, and other nonprotein components,
      following the thesis description.
    - Fusion handling in the original study is unresolved.
    - Modern preparation tools constitute a reimplementation unless
      equivalence to the original procedure can be established.

    Refined model:
    - Provisionally remove the fusion and its linkers.
    - Preserve the resulting receptor backbone break explicitly.
    - Do not rebuild missing loops automatically.
    - Evaluate sodium and water retention separately.
    - Waters A:2106 and A:2111 are candidates for further evaluation,
      based on their proximity to ligand and protein polar atoms.

    Neither model is ready for docking.
    """)


@app.cell
def _(structure):
    alternate_atoms = [
        {
            "chain": _chain.name,
            "residue": _residue.name,
            "author_residue_id": str(_residue.seqid),
            "atom": _atom.name,
            "alternate_id": _atom.altloc,
            "occupancy": round(_atom.occ, 2),
        }
        for _chain in structure[0]
        for _residue in _chain
        for _atom in _residue
        if _atom.altloc not in {"\x00", " ", ".", "?"}
    ]

    alternate_atoms


@app.cell
def _(structure):
    lys50_atoms = [
        {
            "atom": _atom.name,
            "alternate_id": (
                _atom.altloc
                if _atom.altloc not in {"\x00", " "}
                else "shared"
            ),
            "occupancy": round(_atom.occ, 2),
        }
        for _chain in structure[0]
        if _chain.name == "A"
        for _residue in _chain
        if _residue.name == "LYS" and _residue.seqid.num == 50
        for _atom in _residue
    ]

    lys50_atoms


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Alternate conformations and incomplete Lys50

    Lys50 and fusion residue Trp1007 have alternate conformations A/B,
    each with modeled occupancy 0.5. Occupancy alone does not favor either.

    Lys50 contains N, CA, C, O, CB, CG, and CD in both conformations.
    Side-chain heavy atoms CE and NZ are absent from both.

    Conformation selection and missing-atom repair remain unresolved.
    No atoms have been changed.
    """)


@app.cell
def _(structure):
    _lys50_distances = []

    for _chain in structure[0]:
        if _chain.name != "A":
            continue
        for _residue in _chain:
            if _residue.name != "LYS" or _residue.seqid.num != 50:
                continue
            for _alt in ("A", "B"):
                _selected_atoms = [
                    _atom for _atom in _residue
                    if _atom.altloc == _alt
                    and not _atom.element.is_hydrogen
                ]
                _reference_atoms = [
                    _atom
                    for _ligand_chain in structure[0]
                    for _ligand in _ligand_chain
                    if _ligand.name == "KNT"
                    for _atom in _ligand
                    if not _atom.element.is_hydrogen
                ]
                _lys50_distances.append({
                    "conformation": _alt,
                    "nearest_KNT_distance_angstrom": round(
                        min(
                            _a.pos.dist(_b.pos)
                            for _a in _selected_atoms
                            for _b in _reference_atoms
                        ),
                        2,
                    ),
                })

    lys50_ligand_distances = _lys50_distances
    lys50_ligand_distances


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Lys50 conformations A and B each have a minimum modeled
    heavy-atom distance of 30.99 Å to crystal pranlukast.
    Neither directly borders the reference ligand.

    Equal occupancy and equal ligand distance do not distinguish
    the conformations. Selection requires local geometry checks.
    Missing CE/NZ atoms remain a separate repair requirement.
    """)


@app.cell
def _(structure):
    # Standard internal amino-acid heavy atoms.
    # Terminal OXT and hydrogens are intentionally excluded.
    _backbone = {"N", "CA", "C", "O"}

    _sidechains = {
        "GLY": "",
        "ALA": "CB",
        "VAL": "CB CG1 CG2",
        "LEU": "CB CG CD1 CD2",
        "ILE": "CB CG1 CG2 CD1",
        "SER": "CB OG",
        "THR": "CB OG1 CG2",
        "CYS": "CB SG",
        "MET": "CB CG SD CE",
        "PRO": "CB CG CD",
        "ASP": "CB CG OD1 OD2",
        "ASN": "CB CG OD1 ND2",
        "GLU": "CB CG CD OE1 OE2",
        "GLN": "CB CG CD OE1 NE2",
        "LYS": "CB CG CD CE NZ",
        "ARG": "CB CG CD NE CZ NH1 NH2",
        "HIS": "CB CG ND1 CD2 CE1 NE2",
        "PHE": "CB CG CD1 CD2 CE1 CE2 CZ",
        "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH",
        "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    }

    _missing_rows = []

    for _chain in structure[0]:
        if _chain.name != "A":
            continue

        for _residue in _chain:
            if (
                _residue.het_flag != "A"
                or not 1 <= _residue.seqid.num <= 311
            ):
                continue

            if _residue.name not in _sidechains:
                raise ValueError(f"Unsupported residue: {_residue.name}")

            _expected = _backbone | set(
                _sidechains[_residue.name].split()
            )

            _alternates = sorted({
                _atom.altloc
                for _atom in _residue
                if _atom.altloc not in {"\x00", " ", ".", "?"}
            }) or ["shared"]

            for _alternate in _alternates:
                _present = {
                    _atom.name
                    for _atom in _residue
                    if not _atom.element.is_hydrogen
                    and (
                        _atom.altloc in {"\x00", " ", ".", "?"}
                        or _atom.altloc == _alternate
                    )
                }

                _missing = sorted(_expected - _present)

                if _missing:
                    _missing_rows.append({
                        "residue": (
                            f"{_chain.name}:"
                            f"{_residue.name}:{_residue.seqid}"
                        ),
                        "conformation": _alternate,
                        "missing_heavy_atoms": _missing,
                    })

    missing_receptor_heavy_atoms = _missing_rows
    missing_receptor_heavy_atoms
    return (missing_receptor_heavy_atoms,)


@app.cell
def _(missing_receptor_heavy_atoms, structure):
    _incomplete_ids = {
        _row["residue"]
        for _row in missing_receptor_heavy_atoms
    }

    _knt_heavy_atoms = [
        _atom
        for _chain in structure[0]
        for _residue in _chain
        if _residue.name == "KNT"
        for _atom in _residue
        if not _atom.element.is_hydrogen
    ]

    _incomplete_distances = []

    for _chain in structure[0]:
        for _residue in _chain:
            _identifier = (
                f"{_chain.name}:{_residue.name}:{_residue.seqid}"
            )

            if _identifier not in _incomplete_ids:
                continue

            _incomplete_distances.append({
                "residue": _identifier,
                "nearest_modeled_atom_to_KNT_angstrom": round(
                    min(
                        _atom.pos.dist(_reference.pos)
                        for _atom in _residue
                        if not _atom.element.is_hydrogen
                        for _reference in _knt_heavy_atoms
                    ),
                    2,
                ),
            })

    incomplete_residue_distances = sorted(
        _incomplete_distances,
        key=lambda row: row[
            "nearest_modeled_atom_to_KNT_angstrom"
        ],
    )

    incomplete_residue_distances[:10]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Missing-heavy-atom audit

    The atom-name audit found incomplete side chains among modeled
    receptor residues, but no missing backbone N, CA, C, or O atoms.
    Entirely unobserved residues were assessed separately.

    The nearest incomplete residues to crystal pranlukast are:
    - Gln274: 6.61 Å
    - Lys183: 6.64 Å
    - Val188: 6.75 Å

    Distances use existing heavy atoms only. Reconstructed side chains
    may approach the ligand more closely and require inspection for
    geometry, clashes, and pocket effects.
    """)


@app.cell
def _():
    import importlib.util
    import importlib.metadata

    repair_tool_status = []

    for _module, _package in [
        ("pdbfixer", "pdbfixer"),
        ("openmm", "OpenMM"),
    ]:
        _available = importlib.util.find_spec(_module) is not None

        try:
            _version = importlib.metadata.version(_package)
        except importlib.metadata.PackageNotFoundError:
            _version = "not reported"

        repair_tool_status.append({
            "tool": _module,
            "available": _available,
            "version": _version,
        })

    repair_tool_status


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Repair-tool installation — 2026-12-03

    Installed PDBFixer 1.12 and OpenMM 8.6.1 into the bignay
    Conda environment from conda-forge, with four supporting packages.
    The installation plan changed no existing packages.

    Verification:
    - pip check: no broken requirements.
    - OpenMM installation test: Reference, CPU, and OpenCL passed;
      force differences were within test tolerances.

    Environment snapshots are saved under environment/.
    No receptor repair has been performed.
    """)


@app.cell
def _():
    import pdbfixer
    import openmm
    from importlib.metadata import version

    {
        "pdbfixer_version": version("pdbfixer"),
        "openmm_version": openmm.__version__,
        "status": "imports succeeded",
    }
    return openmm, pdbfixer, version


@app.cell
def _(structure):
    _local_residues = {
        _residue.seqid.num: _residue
        for _chain in structure[0]
        if _chain.name == "A"
        for _residue in _chain
        if _residue.het_flag == "A"
        and _residue.seqid.num in {49, 50, 51}
    }

    def _position(residue, name, alternate):
        _matches = [
            atom for atom in residue
            if atom.name == name
            and atom.altloc in {"\x00", " ", alternate}
        ]
        if len(_matches) != 1:
            raise ValueError(f"Ambiguous or missing atom: {name}")
        return _matches[0].pos

    lys50_backbone_checks = [
        {
            "conformation": _alt,
            "49_C_to_50_N_angstrom": round(
                _position(_local_residues[49], "C", _alt).dist(
                    _position(_local_residues[50], "N", _alt)
                ), 3
            ),
            "50_C_to_51_N_angstrom": round(
                _position(_local_residues[50], "C", _alt).dist(
                    _position(_local_residues[51], "N", _alt)
                ), 3
            ),
        }
        for _alt in ("A", "B")
    ]

    lys50_backbone_checks


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lys50 alternate-conformation policy

    A/B occupancies are equal (0.5). Both conformations have comparable
    backbone C–N connections to residues 49 and 51 (approximately 1.35 Å)
    and the same minimum modeled-atom distance to pranlukast (30.99 Å).

    Use conformation A provisionally as a deterministic tie-break for
    the initial refined model. Retain shared atoms. Missing CE/NZ atoms
    require repair, followed by local geometry and clash assessment.
    """)


@app.cell
def _(structure):
    refined_receptor_draft = structure.clone()

    # Retain modeled receptor residues; remove fusion, linkers,
    # ligand, waters, ions, and other nonprotein components.
    for _model in refined_receptor_draft:
        for _chain in _model:
            for _index in range(len(_chain) - 1, -1, -1):
                _residue = _chain[_index]
                if not (
                    _chain.name == "A"
                    and _residue.het_flag == "A"
                    and 1 <= _residue.seqid.num <= 311
                ):
                    del _chain[_index]

    # Select Lys50 alternate A, preserving shared atoms.
    for _chain in refined_receptor_draft[0]:
        for _residue in _chain:
            if _residue.name == "LYS" and _residue.seqid.num == 50:
                for _index in range(len(_residue) - 1, -1, -1):
                    if _residue[_index].altloc == "B":
                        del _residue[_index]

    {
        "original_residues": sum(
            len(_chain) for _chain in structure[0]
        ),
        "draft_residues": sum(
            len(_chain) for _chain in refined_receptor_draft[0]
        ),
    }
    return (refined_receptor_draft,)


@app.cell
def _(gemmi, refined_receptor_draft):
    segmented_receptor_draft = gemmi.Structure()
    segmented_receptor_draft.name = "6RZ4_refined_draft"

    _model = gemmi.Model("1")
    _segment_a = gemmi.Chain("A")
    _segment_b = gemmi.Chain("B")

    for _chain in refined_receptor_draft[0]:
        for _residue in _chain:
            if _residue.seqid.num <= 222:
                _segment_a.add_residue(_residue.clone())
            else:
                _segment_b.add_residue(_residue.clone())

    _model.add_chain(_segment_a)
    _model.add_chain(_segment_b)
    segmented_receptor_draft.add_model(_model)

    segment_summary = [
        {
            "working_chain": _chain.name,
            "first_residue": str(_chain[0].seqid),
            "last_residue": str(_chain[-1].seqid),
            "modeled_residues": len(_chain),
        }
        for _chain in segmented_receptor_draft[0]
    ]

    segment_summary
    return (segmented_receptor_draft,)


@app.cell
def _(pdbfixer, segmented_receptor_draft):
    import io

    repair_diagnostic = pdbfixer.PDBFixer(
        pdbfile=io.StringIO(
            segmented_receptor_draft.make_pdb_string()
        )
    )

    repair_diagnostic.findMissingResidues()

    # Explicitly disable insertion of missing residues or loops.
    repair_diagnostic.missingResidues = {}

    repair_diagnostic.findMissingAtoms()

    repair_proposal = {
        "missing_heavy_atoms": [
            {
                "working_chain": _residue.chain.id,
                "residue": f"{_residue.name}:{_residue.id}",
                "atoms": [_atom.name for _atom in _atoms],
            }
            for _residue, _atoms
            in repair_diagnostic.missingAtoms.items()
        ],
        "terminal_atoms": [
            {
                "working_chain": _residue.chain.id,
                "residue": f"{_residue.name}:{_residue.id}",
                "atoms": _names,
            }
            for _residue, _names
            in repair_diagnostic.missingTerminals.items()
        ],
    }

    repair_proposal
    return io, repair_proposal


@app.cell
def _(mo):
    repair_button = mo.ui.run_button(label="Build side-chain repair draft")
    repair_button
    return (repair_button,)


@app.cell
def _(io, mo, openmm, pdbfixer, repair_button, segmented_receptor_draft):
    mo.stop(
        not repair_button.value,
        mo.md("Click the button to build the repair draft."),
    )

    # Start fresh rather than changing the diagnostic object.
    _sidechain_fixer = pdbfixer.PDBFixer(
        pdbfile=io.StringIO(
            segmented_receptor_draft.make_pdb_string()
        ),
        platform=openmm.Platform.getPlatformByName("CPU"),
    )

    _sidechain_fixer.findMissingResidues()
    _sidechain_fixer.missingResidues = {}  # No loop reconstruction.
    _sidechain_fixer.findMissingAtoms()
    _sidechain_fixer.missingTerminals = {}  # No terminal OXT additions.

    _atoms_before = _sidechain_fixer.topology.getNumAtoms()
    _expected_additions = sum(
        len(_atoms)
        for _atoms in _sidechain_fixer.missingAtoms.values()
    )

    _sidechain_fixer.addMissingAtoms(seed=20261203)

    repaired_receptor_draft = _sidechain_fixer

    {
        "atoms_before": _atoms_before,
        "expected_sidechain_additions": _expected_additions,
        "atoms_after": repaired_receptor_draft.topology.getNumAtoms(),
        "residues_after": (
            repaired_receptor_draft.topology.getNumResidues()
        ),
    }
    return (repaired_receptor_draft,)


@app.cell
def _(io, pdbfixer, repaired_receptor_draft, segmented_receptor_draft):
    import numpy as np
    from openmm import unit

    _before_check = pdbfixer.PDBFixer(
        pdbfile=io.StringIO(
            segmented_receptor_draft.make_pdb_string()
        )
    )

    def _atom_key(atom):
        return (
            atom.residue.chain.id,
            atom.residue.id,
            atom.residue.insertionCode,
            atom.name,
        )

    _before_xyz = _before_check.positions.value_in_unit(unit.angstrom)
    _after_xyz = repaired_receptor_draft.positions.value_in_unit(
        unit.angstrom
    )

    _before_map = {
        _atom_key(_atom): np.array(_before_xyz[_atom.index])
        for _atom in _before_check.topology.atoms()
    }
    _after_map = {
        _atom_key(_atom): np.array(_after_xyz[_atom.index])
        for _atom in repaired_receptor_draft.topology.atoms()
    }

    _missing_original = sorted(set(_before_map) - set(_after_map))

    _displacements = [
        np.linalg.norm(_after_map[_key] - _xyz)
        for _key, _xyz in _before_map.items()
        if _key in _after_map
    ]

    _cross_chain_bonds = [
        {
            "atom_1": _atom_key(_a),
            "atom_2": _atom_key(_b),
        }
        for _a, _b in repaired_receptor_draft.topology.bonds()
        if _a.residue.chain.id != _b.residue.chain.id
        and {_a.name, _b.name} == {"C", "N"}
    ]

    repair_integrity = {
        "missing_original_atoms": _missing_original,
        "maximum_original_atom_displacement_angstrom": float(
            max(_displacements)
        ),
        "cross_chain_backbone_bonds": _cross_chain_bonds,
        "all_coordinates_finite": bool(
            np.isfinite(np.asarray(_after_xyz)).all()
        ),
    }

    repair_integrity
    return np, repair_integrity, unit


@app.cell
def _(mo):
    save_repair_button = mo.ui.run_button(label="Save side-chain repair draft")
    save_repair_button
    return (save_repair_button,)


@app.cell
def _(
    Path,
    io,
    mo,
    openmm,
    repair_integrity,
    repair_proposal,
    repaired_receptor_draft,
    save_repair_button,
    version,
):
    mo.stop(not save_repair_button.value)

    import json
    import hashlib
    from openmm.app import PDBFile

    _draft_path = Path(
        "inputs/prepared/6rz4/refined-sidechains-draft.pdb"
    )
    _record_path = Path("records/6rz4-sidechain-repair-draft.json")

    if _draft_path.exists() or _record_path.exists():
        raise FileExistsError("Draft or record exists; refusing to overwrite.")

    _buffer = io.StringIO()
    PDBFile.writeFile(
        repaired_receptor_draft.topology,
        repaired_receptor_draft.positions,
        _buffer,
        keepIds=True,
    )
    _pdb_text = _buffer.getvalue()

    _record = {
        "status": "side-chain repair draft; QC incomplete",
        "pdbfixer_version": version("pdbfixer"),
        "openmm_version": openmm.__version__,
        "platform": "CPU",
        "seed": 20261203,
        "residues": 288,
        "atoms_before": 2217,
        "atoms_added": 98,
        "atoms_after": 2315,
        "working_to_deposited_chain": {"A": "A", "B": "A"},
        "lys50_alternate": "A; provisional tie-break",
        "loops_rebuilt": False,
        "terminal_OXT_added": False,
        "hydrogens_added": False,
        "integrity_checks": repair_integrity,
        "output": str(_draft_path),
        "output_sha256": hashlib.sha256(
            _pdb_text.encode("utf-8")
        ).hexdigest(),
        "repair_proposal": repair_proposal,
    }

    _draft_path.parent.mkdir(parents=True, exist_ok=True)

    with _draft_path.open("x", encoding="utf-8") as _file:
        _file.write(_pdb_text)

    with _record_path.open("x", encoding="utf-8") as _file:
        json.dump(_record, _file, indent=2)

    {
        "saved_structure": str(_draft_path),
        "saved_record": str(_record_path),
    }


@app.cell
def _(
    io,
    np,
    pdbfixer,
    repaired_receptor_draft,
    segmented_receptor_draft,
    structure,
    unit,
):

    # Atom identities before repair.
    _original_check = pdbfixer.PDBFixer(
        pdbfile=io.StringIO(
            segmented_receptor_draft.make_pdb_string()
        )
    )

    _original_keys = {
        (
            _a.residue.chain.id,
            _a.residue.id,
            _a.residue.insertionCode,
            _a.name,
        )
        for _a in _original_check.topology.atoms()
    }

    _repaired_xyz = (
        repaired_receptor_draft.positions.value_in_unit(unit.angstrom)
    )

    _reference_xyz = np.array([
        [_a.pos.x, _a.pos.y, _a.pos.z]
        for _chain in structure[0]
        for _residue in _chain
        if _residue.name == "KNT"
        for _a in _residue
        if not _a.element.is_hydrogen
    ])

    _rows = []

    for _atom in repaired_receptor_draft.topology.atoms():
        _key = (
            _atom.residue.chain.id,
            _atom.residue.id,
            _atom.residue.insertionCode,
            _atom.name,
        )

        if _key in _original_keys:
            continue

        if (
            _atom.residue.chain.id,
            _atom.residue.id,
        ) not in {("B", "274"), ("A", "183"), ("A", "188")}:
            continue

        _xyz = np.asarray(_repaired_xyz[_atom.index])
        _distance = np.linalg.norm(
            _reference_xyz - _xyz, axis=1
        ).min()

        _rows.append({
            "working_residue": (
                f"{_atom.residue.chain.id}:"
                f"{_atom.residue.name}:{_atom.residue.id}"
            ),
            "added_atom": _atom.name,
            "nearest_KNT_distance_angstrom": round(
                float(_distance), 2
            ),
        })

    rebuilt_pocket_distances = sorted(
        _rows,
        key=lambda row: row["nearest_KNT_distance_angstrom"],
    )

    rebuilt_pocket_distances


@app.cell
def _(
    io,
    np,
    pdbfixer,
    repaired_receptor_draft,
    segmented_receptor_draft,
    unit,
):
    _before = pdbfixer.PDBFixer(
        pdbfile=io.StringIO(
            segmented_receptor_draft.make_pdb_string()
        )
    )

    _original_ids = {
        (
            _a.residue.chain.id,
            _a.residue.id,
            _a.residue.insertionCode,
            _a.name,
        )
        for _a in _before.topology.atoms()
    }

    _atoms = list(repaired_receptor_draft.topology.atoms())
    _xyz = np.asarray(
        repaired_receptor_draft.positions.value_in_unit(unit.angstrom)
    )

    _neighbors = { _a.index: set() for _a in _atoms }

    for _a, _b in repaired_receptor_draft.topology.bonds():
        _neighbors[_a.index].add(_b.index)
        _neighbors[_b.index].add(_a.index)

    _contacts = []
    _seen = set()

    for _a in _atoms:
        _identity = (
            _a.residue.chain.id,
            _a.residue.id,
            _a.residue.insertionCode,
            _a.name,
        )
        if _identity in _original_ids:
            continue

        # Exclude atoms separated by up to three covalent bonds.
        _excluded = {_a.index}
        _frontier = {_a.index}
        for _step in range(3):
            _frontier = {
                _j for _i in _frontier for _j in _neighbors[_i]
            } - _excluded
            _excluded.update(_frontier)

        for _b in _atoms:
            _pair = tuple(sorted((_a.index, _b.index)))
            if _b.index in _excluded or _pair in _seen:
                continue

            _distance = float(
                np.linalg.norm(_xyz[_a.index] - _xyz[_b.index])
            )
            if _distance < 2.0:
                _seen.add(_pair)
                _contacts.append({
                    "atom_1": (
                        f"{_a.residue.chain.id}:"
                        f"{_a.residue.name}{_a.residue.id}:{_a.name}"
                    ),
                    "atom_2": (
                        f"{_b.residue.chain.id}:"
                        f"{_b.residue.name}{_b.residue.id}:{_b.name}"
                    ),
                    "distance_angstrom": round(_distance, 3),
                })

    short_added_atom_contacts = sorted(
        _contacts, key=lambda row: row["distance_angstrom"]
    )

    short_added_atom_contacts
    return (short_added_atom_contacts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Post-repair short-contact screen

    A preliminary screen of contacts involving added heavy atoms,
    excluding atom pairs separated by up to three covalent bonds,
    found three distances below 2.0 Å:

    - Asp16 OD1 – Ala12 O: 1.410 Å
    - Lys265 NZ – Phe259 CE2: 1.610 Å
    - Asp20 OD2 – Thr17 O: 1.867 Å

    The repair draft is not accepted for downstream preparation.
    These contacts require inspection and correction. This screen
    is not a MolProbity clashscore.
    """)


@app.cell
def _(repaired_receptor_draft):
    _expected_bonds = {
        ("A", "16"): [
            ("CA", "CB"), ("CB", "CG"),
            ("CG", "OD1"), ("CG", "OD2"),
        ],
        ("A", "20"): [
            ("CA", "CB"), ("CB", "CG"),
            ("CG", "OD1"), ("CG", "OD2"),
        ],
        ("B", "265"): [
            ("CA", "CB"), ("CB", "CG"), ("CG", "CD"),
            ("CD", "CE"), ("CE", "NZ"),
        ],
    }

    _actual_bonds = {
        _key: set() for _key in _expected_bonds
    }

    for _a, _b in repaired_receptor_draft.topology.bonds():
        if _a.residue != _b.residue:
            continue

        _key = (_a.residue.chain.id, _a.residue.id)

        if _key in _actual_bonds:
            _actual_bonds[_key].add(
                tuple(sorted((_a.name, _b.name)))
            )

    repair_bond_checks = [
        {
            "working_residue": f"{_key[0]}:{_key[1]}",
            "missing_expected_bonds": [
                f"{_left}–{_right}"
                for _left, _right in _bonds
                if tuple(sorted((_left, _right)))
                not in _actual_bonds[_key]
            ],
        }
        for _key, _bonds in _expected_bonds.items()
    ]

    repair_bond_checks
    return (repair_bond_checks,)


@app.cell
def _(io, mo, py3Dmol, repaired_receptor_draft):
    from openmm.app import PDBFile as _ViewerPDBFile

    _repair_buffer = io.StringIO()
    _ViewerPDBFile.writeFile(
        repaired_receptor_draft.topology,
        repaired_receptor_draft.positions,
        _repair_buffer,
        keepIds=True,
    )

    _clash_view = py3Dmol.view(width=800, height=500)
    _clash_view.addModel(_repair_buffer.getvalue(), "pdb")
    _clash_view.setStyle({}, {})

    _clash_view.addStyle(
        {"chain": "A", "resi": 16},
        {"stick": {"colorscheme": "magentaCarbon"}},
    )
    _clash_view.addStyle(
        {"chain": "A", "resi": 12},
        {"stick": {"colorscheme": "cyanCarbon"}},
    )

    _clash_view.addStyle(
        {"chain": "A", "resi": 16, "atom": "OD1"},
        {"sphere": {"radius": 0.35, "color": "orange"}},
    )
    _clash_view.addStyle(
        {"chain": "A", "resi": 12, "atom": "O"},
        {"sphere": {"radius": 0.35, "color": "yellow"}},
    )
    _clash_view.zoomTo({"chain": "A", "resi": [12, 16]})
    _clash_view.setBackgroundColor("white")

    mo.iframe(_clash_view._make_html(), height=520)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    PDBFixer 1.12 uses a soft potential for heavy-atom construction.
    Its additional clash-recovery procedure is triggered below 1.3 Å,
    which is less than all three flagged contact distances.

    Atom completion therefore did not establish acceptable geometry.
    The first repair draft remains rejected pending targeted side-chain
    reconstruction and independent QC.
    """)


@app.cell
def _(mo):
    save_qc_button = mo.ui.run_button(label="Save draft QC findings")
    save_qc_button
    return (save_qc_button,)


@app.cell
def _(
    Path,
    mo,
    repair_bond_checks,
    repair_integrity,
    save_qc_button,
    short_added_atom_contacts,
):
    mo.stop(not save_qc_button.value)

    import json as _qc_json

    _qc_path = Path("records/archive/6rz4-sidechain-repair-draft-qc.json")

    _qc_record = {
        "status": "rejected_pending_correction",
        "structure": "inputs/prepared/6rz4/refined-sidechains-draft.pdb",
        "integrity_checks": repair_integrity,
        "sidechain_connectivity_checks": repair_bond_checks,
        "short_contact_screen": {
            "cutoff_angstrom": 2.0,
            "excluded_covalent_separation_bonds": 3,
            "scope": "protein pairs involving at least one added atom",
            "contacts": short_added_atom_contacts,
            "is_molprobity": False,
        },
        "reason": "Three short nonbonded contacts require correction.",
    }

    with _qc_path.open("x", encoding="utf-8") as _qc_file:
        _qc_json.dump(_qc_record, _qc_file, indent=2)

    str(_qc_path)


@app.cell
def _(np, repaired_receptor_draft, unit):
    _targets = {("A", "16"), ("A", "20"), ("B", "265")}
    _xyz = np.asarray(
        repaired_receptor_draft.positions.value_in_unit(unit.angstrom)
    )

    _bond_rows = []

    for _a, _b in repaired_receptor_draft.topology.bonds():
        if _a.residue != _b.residue:
            continue

        _residue = _a.residue
        if (_residue.chain.id, _residue.id) not in _targets:
            continue

        _bond_rows.append({
            "residue": (
                f"{_residue.chain.id}:"
                f"{_residue.name}:{_residue.id}"
            ),
            "bond": f"{_a.name}–{_b.name}",
            "length_angstrom": round(
                float(np.linalg.norm(
                    _xyz[_a.index] - _xyz[_b.index]
                )),
                3,
            ),
        })

    affected_residue_bond_lengths = _bond_rows
    affected_residue_bond_lengths


@app.cell
def _():
    def make_modeller_repair_draft():
        import modeller
        from modeller.scripts import complete_pdb

        modeller.log.none()

        env = modeller.Environ()
        env.libs.topology.read(file="$(LIB)/top_heav.lib")
        env.libs.parameters.read(file="$(LIB)/par.lib")

        model = complete_pdb(
            env,
            "inputs/prepared/6rz4/refined-sidechains-draft.pdb",
            transfer_res_num=True,
            patch_default=False,
        )

        targets = {
            ("A", "16"): {"CG", "OD1", "OD2"},
            ("A", "20"): {"CG", "OD1", "OD2"},
            ("B", "265"): {"CG", "CD", "CE", "NZ"},
        }

        mobile_atoms = [
            atom
            for atom in model.atoms
            if atom.name in targets.get(
                (atom.residue.chain.name, atom.residue.num),
                set(),
            )
        ]

        if len(mobile_atoms) != 10:
            raise ValueError("Unexpected repair atom selection.")

        return model, mobile_atoms


    _preview_model, _preview_mobile = make_modeller_repair_draft()

    modeller_setup_summary = {
        "total_atoms": len(_preview_model.atoms),
        "residues": len(_preview_model.residues),
        "atoms_selected_for_movement": len(_preview_mobile),
    }

    modeller_setup_summary
    return (make_modeller_repair_draft,)


@app.cell
def _(mo):
    modeller_run_button = mo.ui.run_button(
        label="Run constrained side-chain minimization"
    )
    modeller_run_button
    return (modeller_run_button,)


@app.cell
def _(make_modeller_repair_draft, mo, modeller_run_button, np):
    mo.stop(not modeller_run_button.value)

    import modeller as _modeller
    from modeller.optimizers import ConjugateGradients as _CG

    modeller_candidate, _mobile = make_modeller_repair_draft()

    # Include interactions between selected and surrounding fixed atoms.
    modeller_candidate.env.edat.dynamic_sphere = True
    modeller_candidate.env.edat.nonbonded_sel_atoms = 1

    modeller_candidate.restraints.make(
        _modeller.Selection(modeller_candidate),
        restraint_type="stereo",
        spline_on_site=False,
    )

    _before_coordinates = np.array([
        [_a.x, _a.y, _a.z]
        for _a in modeller_candidate.atoms
    ])

    _mobile_ids = {
        (_a.residue.chain.name, _a.residue.num, _a.name)
        for _a in _mobile
    }

    _CG().optimize(
        _modeller.Selection(_mobile),
        max_iterations=500,
        min_atom_shift=0.001,
    )

    _after_coordinates = np.array([
        [_a.x, _a.y, _a.z]
        for _a in modeller_candidate.atoms
    ])

    _fixed_indices = [
        _i
        for _i, _a in enumerate(modeller_candidate.atoms)
        if (_a.residue.chain.name, _a.residue.num, _a.name)
        not in _mobile_ids
    ]

    modeller_minimization_summary = {
        "mobile_atoms": len(_mobile),
        "maximum_fixed_atom_displacement_angstrom": float(
            np.linalg.norm(
                _after_coordinates[_fixed_indices]
                - _before_coordinates[_fixed_indices],
                axis=1,
            ).max()
        ),
        "all_coordinates_finite": bool(
            np.isfinite(_after_coordinates).all()
        ),
    }

    modeller_minimization_summary
    return modeller_candidate, modeller_minimization_summary


@app.cell
def _(Path, modeller_candidate, np, repaired_receptor_draft):
    import json as _screen_json

    _preparation = _screen_json.loads(
        Path("records/6rz4-sidechain-repair-draft.json").read_text()
    )

    _added_ids = {
        (_row["working_chain"], _row["residue"].split(":")[1], _name)
        for _row in _preparation["repair_proposal"]["missing_heavy_atoms"]
        for _name in _row["atoms"]
    }

    _candidate_coordinates = {
        (_a.residue.chain.name, _a.residue.num, _a.name):
            np.array([_a.x, _a.y, _a.z])
        for _a in modeller_candidate.atoms
    }

    _atoms = list(repaired_receptor_draft.topology.atoms())
    _atom_ids = [
        (_a.residue.chain.id, _a.residue.id, _a.name)
        for _a in _atoms
    ]

    if (
        len(_candidate_coordinates) != len(_atoms)
        or set(_atom_ids) != set(_candidate_coordinates)
        or not _added_ids <= set(_atom_ids)
    ):
        raise ValueError("Candidate atom identities do not match the draft.")

    _xyz = np.array([
        _candidate_coordinates[_key] for _key in _atom_ids
    ])

    _neighbors = {_a.index: set() for _a in _atoms}
    for _a, _b in repaired_receptor_draft.topology.bonds():
        _neighbors[_a.index].add(_b.index)
        _neighbors[_b.index].add(_a.index)

    _contacts = []
    _seen = set()

    for _a in _atoms:
        if _atom_ids[_a.index] not in _added_ids:
            continue

        _excluded = {_a.index}
        _frontier = {_a.index}
        for _step in range(3):
            _frontier = {
                _j for _i in _frontier for _j in _neighbors[_i]
            } - _excluded
            _excluded.update(_frontier)

        for _b in _atoms:
            _pair = tuple(sorted((_a.index, _b.index)))
            if _b.index in _excluded or _pair in _seen:
                continue

            _distance = float(
                np.linalg.norm(_xyz[_a.index] - _xyz[_b.index])
            )
            if _distance < 2.0:
                _seen.add(_pair)
                _contacts.append({
                    "atom_1": ":".join(_atom_ids[_a.index]),
                    "atom_2": ":".join(_atom_ids[_b.index]),
                    "distance_angstrom": round(_distance, 3),
                })

    candidate_contact_screen = {
        "added_atoms_screened": len(_added_ids),
        "contacts_below_2_angstrom": sorted(
            _contacts, key=lambda row: row["distance_angstrom"]
        ),
    }

    candidate_contact_screen
    return (candidate_contact_screen,)


@app.cell
def _():
    import shutil as _qc_shutil

    local_qc_tools = {
        _tool: _qc_shutil.which(_tool)
        for _tool in (
            "phenix.molprobity",
            "molprobity",
            "phenix.rotalyze",
            "phenix.ramalyze",
        )
    }

    local_qc_tools


@app.cell
def _(mo):
    save_candidate_button = mo.ui.run_button(
        label="Save MODELLER candidate"
    )
    save_candidate_button
    return (save_candidate_button,)


@app.cell
def _(
    Path,
    candidate_contact_screen,
    mo,
    modeller_candidate,
    modeller_minimization_summary,
    save_candidate_button,
):
    mo.stop(not save_candidate_button.value)

    import json as _candidate_json

    _candidate_path = Path(
        "inputs/prepared/6rz4/refined-modeller-candidate.pdb"
    )
    _candidate_record = Path(
        "records/archive/6rz4-modeller-candidate.json"
    )

    if _candidate_path.exists() or _candidate_record.exists():
        raise FileExistsError("Candidate or record already exists.")

    modeller_candidate.write(file=str(_candidate_path))

    with _candidate_record.open("x") as _file:
        _candidate_json.dump({
            "status": "provisional; formal geometry QC not run",
            "structure": str(_candidate_path),
            "method": "constrained local minimization; no rotamer sampling",
            "max_iterations": 500,
            "min_atom_shift_angstrom": 0.001,
            "minimization_checks": modeller_minimization_summary,
            "contact_screen": candidate_contact_screen,
        }, _file, indent=2)

    str(_candidate_path)


if __name__ == "__main__":
    app.run()
