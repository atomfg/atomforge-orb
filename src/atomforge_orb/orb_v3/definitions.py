from atomforge_core.elements import symbol
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "orb-v3"

OrbV3SupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

OrbV3ResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
)

OrbV3Metadata = ModelMetadata(
    id=model_kind,
    name="Orb V3",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/orbital-materials/orb-models",
            kind="repo",
        ),
        Reference(
            label="Paper",
            url="https://arxiv.org/abs/2504.06231",
            kind="paper",
        ),
        Reference(
            label="Paper",
            url="https://arxiv.org/abs/2410.22570",
            kind="paper",
        ),
    ),
)


# Every orb model embeds atomic numbers 0-117 (an embedding of 118 classes);
# 1-117 run, 118 raises in the embedding. A hard limit, checked by atomforge.
ELEMENTS = frozenset(symbol(z) for z in range(1, 118))
# orb-models handles fully periodic and fully isolated systems; it raises
# NotImplementedError for periodicity along a subset of axes.
PERIODICITY = frozenset({"periodic", "isolated"})


_BUCKET = (
    "https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields"
)

_TRAINING = {
    "omat": (("OMat24",), "PBE/PBE+U"),
    "mpa": (("MPtrj", "Alexandria"), "PBE/PBE+U"),
    "omol": (("OMol25",), "wB97M-V/def2-TZVPD"),
}


def checkpoint_url(key: str) -> str:
    """The URL orb-models 0.7.0 downloads a pretrained checkpoint from, with
    its release date as the revision."""
    if key.endswith("-omol"):
        return f"{_BUCKET}/{key}-20250820.ckpt"
    return f"{_BUCKET}/orb-v3/{key}-20250404.ckpt"


def orb_v3_variant_info(spec) -> VariantInfo:
    training_data, level_of_theory = _TRAINING[spec.training_data]
    cutoff = (
        "no cutoff"
        if spec.cutoff is None
        else "unlimited neighbours"
        if spec.cutoff == "inf"
        else "at most 20 neighbours"
    )
    return VariantInfo(
        description=f"{spec.force_mode.capitalize()} forces, {cutoff}.",
        training_data=training_data,
        level_of_theory=level_of_theory,
        checkpoint=checkpoint_url(spec.get_key()),
        # Only the OMol25 models take total charge and spin multiplicity.
        reads_charge=spec.training_data == "omol",
        reads_spin=spec.training_data == "omol",
        elements=ELEMENTS,
        periodicity=PERIODICITY,
    )
