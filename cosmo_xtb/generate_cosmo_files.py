"""Stage 1 of the generated dataset: one COSMO sigma profile per molecule.

For clozapine and for every unique solvent in the grid:

1. a rough 3D geometry from RDKit/MMFF (several conformers, lowest energy kept),
2. refinement with GFN2-xTB,
3. an ORCA ``COSMORS`` single point on the refined geometry.

What is kept is ``<name>.solute.orcacosmo``, the molecule's own sigma profile.
The solvent named inside ``!COSMORS(...)`` only affects an auxiliary reference
file that is discarded, so it is left at water throughout.

Writes ``cosmo_calcs/cosmo_manifest.csv``, which stage 2 reads. Molecules whose
profile already exists are skipped, so the script can be stopped and restarted.

Environment: RDKit, ``opi`` (the ORCA Python interface), and both ``xtb`` and
ORCA on PATH. Run it inside the OPI virtual environment.

    python generate_cosmo_files.py --grid first_100.csv --workdir cosmo_calcs
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from opi.core import Calculator
from opi.input.structures.structure import Structure
from rdkit import Chem
from rdkit.Chem import AllChem

#: The exact SMILES used for clozapine in Clozapine_dataset.csv.
CLOZAPINE_SMILES = "ClC1=CC=C2NC=3C=CC=CC3C(=NC2=C1)N4CCN(C)CC4"


def safe_name(name: str) -> str:
    """Turn a solvent name into a filesystem-safe folder and base name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_")


def smiles_to_xyz_block(smiles: str, n_confs: int = 5, seed: int = 42) -> str:
    """Rough starting geometry only; xtb refines it, so MMFF is enough here."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    conformer_ids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, randomSeed=seed)
    if not len(conformer_ids):
        raise RuntimeError("RDKit produced no conformers")

    energies = []
    for conformer_id in conformer_ids:
        properties = AllChem.MMFFGetMoleculeProperties(mol)
        force_field = (
            AllChem.MMFFGetMoleculeForceField(mol, properties, confId=conformer_id)
            if properties is not None
            else None
        )
        if force_field is None:
            force_field = AllChem.UFFGetMoleculeForceField(mol, confId=conformer_id)
        force_field.Minimize(maxIts=2000)
        energies.append((force_field.CalcEnergy(), conformer_id))

    best_conformer = min(energies, key=lambda pair: pair[0])[1]
    return Chem.MolToXYZBlock(mol, confId=best_conformer)


def xtb_optimize_xyz(xyz_path: Path, charge: int = 0, multiplicity: int = 1) -> Path:
    """Refine a geometry with GFN2-xTB. Returns the path to ``xtbopt.xyz``."""
    if shutil.which("xtb") is None:
        raise RuntimeError(
            "xtb was not found on PATH — install it, e.g. `conda install -c conda-forge xtb`"
        )

    work_dir = xyz_path.parent
    command = [
        "xtb", xyz_path.name, "--opt", "--gfn", "2",
        "--chrg", str(charge), "--uhf", str(multiplicity - 1),
    ]
    result = subprocess.run(command, cwd=work_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"xtb optimization failed:\n{result.stdout}\n{result.stderr}")

    optimized = work_dir / "xtbopt.xyz"
    if not optimized.exists():
        raise RuntimeError("xtb finished but xtbopt.xyz was not produced")
    return optimized


def setup_calculation(basename: str, working_dir: Path, structure: Structure, ncores: int) -> Calculator:
    calculation = Calculator(basename=basename, working_dir=working_dir)
    calculation.structure = structure
    calculation.input.add_arbitrary_string("!COSMORS(water)")
    calculation.input.ncores = ncores
    return calculation


def run_and_get_cosmo(smiles: str, name: str, workdir: Path, ncores: int) -> Path | None:
    """Produce one molecule's sigma profile, or ``None`` if any stage failed."""
    mol_dir = workdir / name
    mol_dir.mkdir(parents=True, exist_ok=True)
    out_file = mol_dir / f"{name}.solute.orcacosmo"
    if out_file.exists():
        return out_file  # already done in an earlier run

    try:
        xyz = smiles_to_xyz_block(smiles)
    except Exception as error:  # noqa: BLE001 - one bad molecule must not stop the grid
        print(f"[{name}] RDKit embedding failed: {error}")
        return None

    xyz_path = mol_dir / f"{name}_rdkit.xyz"
    xyz_path.write_text(xyz)

    try:
        optimized_path = xtb_optimize_xyz(xyz_path)
    except Exception as error:  # noqa: BLE001
        print(f"[{name}] xtb optimization failed: {error}")
        return None

    calculation = setup_calculation(name, mol_dir, Structure.from_xyz(optimized_path), ncores)
    calculation.write_input()
    try:
        calculation.run()
    except Exception as error:  # noqa: BLE001
        print(f"[{name}] ORCA run failed: {error}")
        return None

    if not calculation.get_output().terminated_normally():
        print(f"[{name}] ORCA did not terminate normally")
        return None

    return out_file if out_file.exists() else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="first_100.csv",
                        help="CSV with Solvent, Smiles (and Temperature, unused here)")
    parser.add_argument("--workdir", default="cosmo_calcs")
    parser.add_argument("--ncores", type=int, default=4)
    parser.add_argument("--solute-smiles", default=CLOZAPINE_SMILES)
    args = parser.parse_args(argv)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(args.grid)
    unique_solvents = grid.drop_duplicates(subset="Smiles")[["Solvent", "Smiles"]].reset_index(drop=True)
    print(f"{len(grid)} grid rows -> {len(unique_solvents)} unique solvents to run through ORCA")

    log_rows = []

    cosmo_path = run_and_get_cosmo(args.solute_smiles, "clozapine", workdir, args.ncores)
    log_rows.append({"name": "clozapine", "smiles": args.solute_smiles, "cosmo_file": str(cosmo_path)})

    for position, row in unique_solvents.iterrows():
        name = safe_name(row["Solvent"])
        print(f"[{position + 1}/{len(unique_solvents)}] {name}: {row['Smiles']}")
        cosmo_path = run_and_get_cosmo(row["Smiles"], name, workdir, args.ncores)
        log_rows.append({
            "name": name,
            "solvent": row["Solvent"],
            "smiles": row["Smiles"],
            "cosmo_file": str(cosmo_path),
        })

    manifest_path = workdir / "cosmo_manifest.csv"
    pd.DataFrame(log_rows).to_csv(manifest_path, index=False)
    failed = sum(1 for r in log_rows if r["cosmo_file"] == "None")
    print(f"Done. {len(log_rows) - failed} of {len(log_rows)} molecules succeeded.")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
