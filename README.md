# atomforge-orb

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[Orb](https://github.com/orbital-materials/orb-models) v2 and v3
interatomic potentials from Orbital Materials, through `orb-models`.

```python
from atomforge_orb import OrbV2, OrbV3

OrbV3()                                          # orb-v3-conservative-inf-omat
OrbV3(force_mode="direct", cutoff="20", training_data="mpa")
OrbV3(training_data="omol")                      # reads charge and spin
OrbV2()                                          # orb-v2
OrbV2(d3=True, extra="sm")                       # orb-d3-sm-v2
```

Model kinds: `orb-v3` (10 models) and `orb-v2` (5 models).

Properties:

- energy
- forces
- stress (structures periodic in all three directions)

Resources:

- cpu: f32, f64
- cuda: f32, f64

Structures: elements H to Ts (Z 1–117), fully periodic or fully isolated.
orb-models does not support periodicity along only some axes, such as a slab
with `pbc=[True, True, False]`; give a slab a vacuum gap and full periodicity
instead.

## Spec

`OrbV3`:

| Field | Role | Values |
|---|---|---|
| `force_mode` | Variant | `"conservative"` (default): forces and stress as gradients of the energy; `"direct"`: predicted by a head |
| `cutoff` | Variant | `"inf"` (default): every neighbour within 6 Å; `"20"`: at most 20 neighbours; `None` for the OMol25 models |
| `training_data` | Variant | `"omat"` (default, OMat24), `"mpa"` (MPtrj and Alexandria), `"omol"` (OMol25) |
| `matmul_precision` | Setting | `"highest"` (default) or `"high"`: TF32 matrix multiplication, for f32 on cuda only |
| `weights` | local weights | an orb-models checkpoint, e.g. from fine-tuning, for the architecture the variant fields select |

`OrbV2`:

| Field | Role | Values |
|---|---|---|
| `d3` | Variant | `False` (default) or `True`: the models trained with D3 dispersion |
| `extra` | Variant | `None` (default), `"sm"` or `"xs"` (smaller D3 models), `"mptraj_only"` (trained on MPtrj alone, no D3) |
| `matmul_precision` | Setting | as for `OrbV3` |

Both have `environment_profile`: `"tested"` (default) or `"latest"`.
`atomforge model variants orb-v3` lists the models, with their training data
and checkpoints.

## Run the tests

```bash
uv run pytest                            # wiring and host tests
uv run pytest --atomforge-environment    # + worker environments resolve
uv run pytest --atomforge-runtime        # + runs the models
```

The runtime tests download the checkpoints they run into orb-models' cache,
`~/.cache/cached_path`, and keep a copy of one in
`~/.cache/atomforge-orb-tests` for the local weights test.
`tests/test_orb_values.py` compares atomforge's results with orb-models' own
ASE calculator; `tests/orb_values.py` records those values and its docstring
has the command.

## Model notes

The [model notes](https://github.com/atomfg/atomforge-orb/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
checkpoints, elements and boundary conditions, outputs and units, physics,
charge and spin, precision, resources and global state.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs
orb-models, and orb-models downloads the checkpoints.

- Code and models: orb-models and the Orb models are licensed under the
  [Apache License 2.0](https://github.com/orbital-materials/orb-models/blob/main/LICENSE),
  according to the orb-models README.
