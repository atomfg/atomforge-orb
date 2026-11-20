from atomforge_core.model.metadata import ModelMetadata, Reference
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
