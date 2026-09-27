from atomforge_core.model.metadata import ModelMetadata, Reference
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "orb-v2"

OrbV2SupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

OrbV2ResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "gpu"],
    precision=["f32", "f64"],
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
