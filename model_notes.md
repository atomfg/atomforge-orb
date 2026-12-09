# atomforge-orb: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md).

**Package and pins.** The worker environment installs `orb-models` with
torch and ASE on Python 3.12. The `tested` profile pins orb-models 0.7.0,
torch 2.15.0 and ASE 3.29.0, the versions `tests/orb_values.json` was
recorded with; `latest` takes those as lower bounds. Both are capped below
Python 3.13: orb-models 0.7.0 pins `dm-tree==0.1.8`, which has wheels only up
to CPython 3.12 and needs CMake to build from source.

**Checkpoints.** The executor loads a model by its orb-models key
(`ORB_PRETRAINED_MODELS`), and orb-models downloads the checkpoint from
Orbital Materials' public bucket through `cached_path`, into
`~/.cache/cached_path`. Each variant records the URL orb-models 0.7.0 uses,
whose file name carries the release date as the revision: 2025-04-04 for the
orb-v3 OMat24 and MPtrj+Alexandria models, 2025-08-20 for the OMol25 models,
2024-10-11 for the orb-v2 models and 2024-10-14 for `orb-mptraj-only-v2`
(`orb_v3/definitions.py`, `orb_v2/definitions.py`). orb-v3 also takes local
weights: a state dict for the architecture that the variant fields select,
as orb-models' fine-tuning writes it (`weights_path`).

**Variants.** orb-v3 names follow
`orb-v3-<force_mode>-<cutoff>-<training_data>`. The OMol25 models have no
cutoff variant, so the spec brings `cutoff` to `None` for them (with a
warning if another value is given), and each checkpoint is one variant. The
orb-v2 fields map to the five orb-models keys; the `sm` and `xs` models exist
only with D3, `mptraj_only` only without.

**Elements.** Every model embeds the atomic number in 118 classes (0–117):
Z 1 to 117 run, and Z 118 fails in the embedding ("Class values must be
smaller than num_classes"). Probed for orb-v2, orb-v3-conservative-inf-omat
and orb-v3-conservative-omol. The declared elements are this hard limit, not
the training data's coverage.

**Boundary conditions.** orb-models' atoms adapter supports fully periodic
and fully isolated structures, and raises `NotImplementedError` ("We do not
support periodicity along a subset of axes") for any other `pbc`, in every
model. The variants declare `periodic` and `isolated`, so atomforge rejects a
mixed structure before the model runs.

**Outputs and units.** Energy in eV, forces in eV/Å, stress in eV/Å³ as a
3×3 matrix (orb's Voigt order xx, yy, zz, yz, xz, xy). The executor calls
`predict()`, which adds orb's per-element reference energies to the energy
head and converts the direct stress head to eV/Å³; the forward pass alone
does neither. The conservative orb-v3 models return the gradient outputs
(`grad_forces`, `grad_stress`), the direct models the heads' outputs.
Stress is refused unless the structure is periodic in all three directions:
orb-models returns a zero stress for an isolated structure. Per-atom energies
are not declared.

**Physics.** orb-v2 and the direct orb-v3 models predict forces with a head,
so the forces are not the gradient of the energy
(`ModelPhysics(conservative_forces=False)`). No Orb model is rotation
invariant by construction: the architecture is not equivariant, and rotational
symmetry is learned from data (`rotation_invariant=False`). The contracts'
symmetry and finite-difference checks follow these declarations.

**Charge and spin.** Only the OMol25 models read the total charge and the
spin multiplicity, which the executor passes as `atoms.info["charge"]` and
`atoms.info["spin"]`; atomforge fills in a neutral singlet when the structure
gives neither. The other models declare that they read neither, so atomforge
rejects a charged or non-singlet structure for them.

**Training data and level of theory.** OMat24 and MPtrj+Alexandria: PBE/PBE+U.
OMol25: ωB97M-V/def2-TZVPD. orb-v2 `mptraj_only`: MPtrj alone.

**Precision.** f64 runs orb's `float64`; f32 runs `float32-highest`, strict
float32 matrix multiplication. `matmul_precision="high"` selects orb's
`float32-high` (TF32) for f32 on CUDA, the only backend where it means TF32,
and has no effect otherwise.

**Resources.** CPU and CUDA, f32 and f64. MPS is not declared: orb-models
disables compilation on MPS, and the plugin has not run there.

**Global state.** Loading a model sets torch's default dtype and float32
matmul precision process-wide and does not restore them, and orb's atoms
adapter builds input tensors with the default dtype. The executor records
both after loading and sets them around each `compute()`, restoring the
previous values after, so two Orb sessions in one worker do not run with each
other's settings.
