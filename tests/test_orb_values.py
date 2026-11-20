"""The plugin's results agree with orb-models' own ASE calculator.

tests/orb_values.json is written by tests/orb_values.py, which runs
orb-models outside atomforge. Both run at float64 on CPU, so the tolerances
only cover round-off.

    uv run pytest --atomforge-runtime -k orb_values
"""

import json
from pathlib import Path

import pytest

from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_orb.orb_v2.spec import OrbV2
from atomforge_orb.orb_v3.spec import OrbV3

VALUES = json.loads(Path(__file__).with_name("orb_values.json").read_text())
SPECS = {"orb-v2": OrbV2, "orb-v3": OrbV3}
F64_CPU = ExecutionResources(accelerator="cpu", precision="f64", strict=True)

ENERGY_TOL = 1e-6  # eV
FORCES_TOL = 1e-6  # eV/Å
STRESS_TOL = 1e-7  # eV/Å³

PARAMS = [
    pytest.param(case, name, id=f"{case}-{name}")
    for case, entry in VALUES["cases"].items()
    for name in entry["results"]
]


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("case", "structure_name"), PARAMS)
def test_matches_orb_calculator(atomforge_backend, case, structure_name):
    from atomforge_builtins.task.single_point import SinglePoint

    entry = VALUES["cases"][case]
    expected = entry["results"][structure_name]
    structure = StructureData(**VALUES["structures"][structure_name])
    properties = {Property.ENERGY, Property.FORCES}
    if "stress" in expected:
        properties.add(Property.STRESS)

    spec = SPECS[entry["kind"]](**entry["spec"])
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    result = atomforge_backend.execute(task, model=spec, exec_resources=F64_CPU)

    assert result.energy == pytest.approx(expected["energy"], abs=ENERGY_TOL)
    for got, want in zip(result.forces, expected["forces"], strict=True):
        assert got == pytest.approx(want, abs=FORCES_TOL)
    if "stress" in expected:
        for got, want in zip(result.stress, expected["stress"], strict=True):
            assert got == pytest.approx(want, abs=STRESS_TOL)
