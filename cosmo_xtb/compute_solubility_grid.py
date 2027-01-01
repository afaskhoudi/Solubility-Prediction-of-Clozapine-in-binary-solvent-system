"""Stage 2 of the generated dataset: solubility over the temperature grid.

Reads the sigma profiles from stage 1 and solves the solid-liquid equilibrium
with openCOSMO-RS for every (solvent, temperature) row of the grid:

    ln(x) + ln(gamma(x, T)) = -dH_fus / R * (1/T - 1/T_fus)

Two estimates are written for each row, which is what the columns of the final
dataset distinguish:

``x_solute_non_iter``
    Closed form, using gamma at infinite dilution. One openCOSMO-RS call.
``x_solute_iter``
    ``fsolve`` on the full equilibrium condition, so gamma is evaluated at the
    composition being solved for. This is the one the thesis uses.

The thermodynamic constants are clozapine's: dH_fus = 34350 J/mol,
T_fus = 456.43 K, M = 326.82 g/mol. Change them for a different solute.

    python compute_solubility_grid.py --grid first_100.csv \
        --manifest cosmo_calcs/cosmo_manifest.csv --out clozapine_pure_solvent_pretrain_100.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from opencosmorspy.cosmors import COSMORS
from opencosmorspy.parameterization import openCOSMORS24a
from scipy.optimize import fsolve

R = 8.314
DELTA_H_FUSION = 34350.0  # J/mol
T_FUSION = 456.43  # K
MW_CLOZAPINE = 326.82  # g/mol


def compute_ln_gamma(crs: COSMORS, mole_fractions: list[float], temperature: float) -> float:
    """ln(gamma) of the solute at one composition and temperature."""
    crs.clear_jobs()
    crs.add_job(np.array(mole_fractions), temperature, refst="pure_component")
    return crs.calculate()["tot"]["lng"][0][0]


def solubility(
    crs: COSMORS,
    delta_h_fusion: float,
    t_fusion: float,
    temperature: float,
    iterative: bool,
) -> float:
    """Solute mole fraction at saturation."""
    rhs = -delta_h_fusion / R * (1 / temperature - 1 / t_fusion)

    if not iterative:
        ln_gamma_infinite = compute_ln_gamma(crs, [0.0, 1.0], temperature)
        return float(np.exp(rhs - ln_gamma_infinite))

    def equation(x_guess) -> float:
        x_value = float(np.atleast_1d(x_guess)[0])
        x_value = max(1e-15, min(1.0, x_value))
        ln_gamma = compute_ln_gamma(crs, np.array([x_value, 1 - x_value]), temperature)
        return np.abs(ln_gamma + np.log(x_value) - rhs)

    solution = float(np.atleast_1d(fsolve(equation, 1e-5))[0])
    return max(1e-15, min(1.0, solution))


def mole_fraction_to_logs(x_solute: float, mw_solute: float, mw_solvent: float) -> float:
    """Mole fraction to LogS, defined here as log10 of g solute per 100 g solution."""
    mass_solute = x_solute * mw_solute
    mass_solvent = (1 - x_solute) * mw_solvent
    weight_fraction = mass_solute / (mass_solute + mass_solvent)
    return float(np.log10(100 * weight_fraction))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="first_100.csv")
    parser.add_argument("--manifest", default="cosmo_calcs/cosmo_manifest.csv")
    parser.add_argument("--out", default="clozapine_pure_solvent_pretrain_100.csv")
    parser.add_argument("--delta-h-fusion", type=float, default=DELTA_H_FUSION)
    parser.add_argument("--t-fusion", type=float, default=T_FUSION)
    parser.add_argument("--mw-solute", type=float, default=MW_CLOZAPINE)
    args = parser.parse_args(argv)

    grid = pd.read_csv(args.grid)
    manifest = pd.read_csv(args.manifest)

    solute_path = manifest[manifest["name"] == "clozapine"].iloc[0]["cosmo_file"]
    solvents = manifest[manifest["name"] != "clozapine"][["smiles", "cosmo_file"]]
    merged = grid.merge(solvents, left_on="Smiles", right_on="smiles", how="left")

    missing = int(merged["cosmo_file"].isna().sum())
    if missing:
        print(f"[warning] {missing} rows have no matching COSMO file and will be skipped")

    # Sorting by solvent keeps all temperatures of one solvent together, so the
    # pair of sigma profiles is loaded once per solvent instead of once per row.
    merged = merged.sort_values("Solvent").reset_index(drop=True)

    crs = COSMORS(par=openCOSMORS24a())
    current_smiles = None
    results = []

    for position, row in merged.iterrows():
        cosmo_file = row["cosmo_file"]
        mw_solvent = row["MWt (g/mol)"]
        if pd.isna(cosmo_file) or cosmo_file == "None" or pd.isna(mw_solvent):
            continue

        if row["Smiles"] != current_smiles:
            crs.clear_molecules()
            crs.add_molecule([solute_path])
            crs.add_molecule([cosmo_file])
            current_smiles = row["Smiles"]

        temperature = row["Temperature"]
        try:
            x_non_iterative = solubility(crs, args.delta_h_fusion, args.t_fusion, temperature, False)
            x_iterative = solubility(crs, args.delta_h_fusion, args.t_fusion, temperature, True)
        except Exception as error:  # noqa: BLE001 - one failed solve must not stop the grid
            print(f"[{row['Solvent']}, {temperature} K] solve failed: {error}")
            continue

        results.append({
            "Solvent": row["Solvent"],
            "SMILES_1": row["Smiles"],
            "comp_1": 100.0,
            "Temperature": temperature,
            "MWt (g/mol)": mw_solvent,
            "x_solute_non_iter": x_non_iterative,
            "x_solute_iter": x_iterative,
            "LogS_non_iter": mole_fraction_to_logs(x_non_iterative, args.mw_solute, float(mw_solvent)),
            "LogS": mole_fraction_to_logs(x_iterative, args.mw_solute, float(mw_solvent)),
        })

        if (position + 1) % 50 == 0:
            print(f"[{position + 1}/{len(merged)}] rows processed")

    frame = pd.DataFrame(results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"Wrote {len(frame)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
