from atomforge_core.elements import symbol
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "orb-v2"

OrbV2SupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

OrbV2ResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
)

OrbV2Metadata = ModelMetadata(
    id=model_kind,
    name="Orb V2",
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

# The URLs orb-models 0.7.0 downloads the checkpoints from, with their release
# date as the revision.
_CHECKPOINTS = {
    "orb-v2": f"{_BUCKET}/orb-v2-20241011.ckpt",
    "orb-d3-v2": f"{_BUCKET}/orb-d3-v2-20241011.ckpt",
    "orb-d3-sm-v2": f"{_BUCKET}/orb-d3-sm-v2-20241011.ckpt",
    "orb-d3-xs-v2": f"{_BUCKET}/orb-d3-xs-v2-20241011.ckpt",
    "orb-mptraj-only-v2": f"{_BUCKET}/orb-mptraj-only-v2-20241014.ckpt",
}


def orb_v2_variant_info(spec) -> VariantInfo:
    key = spec.get_key()
    size = {"sm": "Small model", "xs": "Extra-small model"}.get(spec.extra, "Model")
    dispersion = "with D3 dispersion" if spec.d3 else "without dispersion"
    return VariantInfo(
        description=f"{size} {dispersion}.",
        training_data=("MPtrj",)
        if spec.extra == "mptraj_only"
        else ("MPtrj", "Alexandria"),
        level_of_theory="PBE/PBE+U",
        checkpoint=_CHECKPOINTS[key],
        elements=ELEMENTS,
        periodicity=PERIODICITY,
    )
