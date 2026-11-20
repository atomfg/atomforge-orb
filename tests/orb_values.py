"""Compute reference values with orb-models' own ASE calculator, outside atomforge.

The plugin's results must agree with what orb-models itself gives. The
reference contract cannot check this: it compares the plugin with its own
first recording. Run from the plugin root, in an environment that has the
`tested` versions:

    uv run --isolated --no-project --python 3.12 \
        --with orb-models==0.7.0 --with "ase>=3.25.0,<4" \
        python tests/orb_values.py

It writes tests/orb_values.json, which tests/test_orb_values.py reads.
"""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import ORB_PRETRAINED_MODELS

OUT = Path(__file__).with_name("orb_values.json")

# case -> (atomforge kind, spec fields, orb-models checkpoint)
CASES = {
    "orb-v2": ("orb-v2", {"d3": False, "extra": None}, "orb-v2"),
    "orb-d3-v2": ("orb-v2", {"d3": True, "extra": None}, "orb-d3-v2"),
    "orb-v3-conservative-inf-omat": (
        "orb-v3",
        {"force_mode": "conservative", "training_data": "omat", "cutoff": "inf"},
        "orb-v3-conservative-inf-omat",
    ),
    "orb-v3-direct-inf-omat": (
        "orb-v3",
        {"force_mode": "direct", "training_data": "omat", "cutoff": "inf"},
        "orb-v3-direct-inf-omat",
    ),
}


def structures() -> dict[str, Atoms]:
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(stdev=0.05, seed=1)
    water = molecule("H2O")
    water.set_cell([10.0, 10.0, 10.0])
    water.center()
    water.pbc = False
    return {"si": si, "water": water}


def as_dict(atoms: Atoms) -> dict:
    return {
        "positions": atoms.positions.tolist(),
        "numbers": atoms.numbers.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def main() -> None:
    systems = structures()
    values = {}
    for case, (kind, spec, checkpoint) in CASES.items():
        model, adapter = ORB_PRETRAINED_MODELS[checkpoint](
            device="cpu", precision="float64"
        )
        calc = ORBCalculator(model, atoms_adapter=adapter, device="cpu")
        values[case] = {"kind": kind, "spec": spec, "results": {}}
        for name, atoms in systems.items():
            atoms = atoms.copy()
            atoms.calc = calc
            result = {
                "energy": float(atoms.get_potential_energy()),
                "forces": np.asarray(atoms.get_forces()).tolist(),
            }
            if all(atoms.pbc):
                # ASE's full 3x3 stress, eV/Å³, from the calculator's Voigt.
                stress = atoms.get_stress(voigt=False)
                result["stress"] = np.asarray(stress).tolist()
            values[case]["results"][name] = result

    data = {
        "versions": {p: version(p) for p in ("orb-models", "torch", "ase")},
        "precision": "f64",
        "structures": {name: as_dict(a) for name, a in systems.items()},
        "cases": values,
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
