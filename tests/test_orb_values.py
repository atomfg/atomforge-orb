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


# What orb cannot take: atomforge rejects it as an incompatibility, before
# the model runs or, for stress, in the executor.

CU_SLAB = StructureData(
    numbers=[29, 29],
    positions=[[0.0, 0.0, 0.0], [1.8, 1.8, 0.0]],
    cell=[[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 15.0]],
    pbc=[True, True, False],
)
WATER = StructureData(
    numbers=[8, 1, 1],
    positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
    cell=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    pbc=[False, False, False],
)
OG = StructureData(
    numbers=[118, 1],
    positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
    cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    pbc=[True, True, True],
)
F32_CPU = ExecutionResources(accelerator="cpu", precision="f32")


def _single_point(backend, spec, structure, properties):
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=F32_CPU)


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("spec", [OrbV2(), OrbV3()], ids=["orb-v2", "orb-v3"])
@pytest.mark.parametrize(
    ("structure", "properties", "message"),
    [
        (CU_SLAB, {Property.ENERGY}, "mixed boundary conditions"),
        (OG, {Property.ENERGY}, "elements Og"),
        (WATER, {Property.ENERGY, Property.STRESS}, "periodic in all three"),
    ],
    ids=["mixed-pbc", "element-118", "isolated-stress"],
)
def test_rejects_what_orb_cannot_take(
    atomforge_backend, spec, structure, properties, message
):
    with pytest.raises(Exception, match=message):
        _single_point(atomforge_backend, spec, structure, properties)
