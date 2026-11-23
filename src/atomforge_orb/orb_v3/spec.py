from typing import Annotated, Literal
from warnings import warn

from pydantic import Field, model_validator

from atomforge_core.model.spec import ModelSpec, Setting, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_orb.orb_v3.definitions import model_kind

# orb-models' pretrained keys, by (force_mode, cutoff, training_data) in
# canonical form: OMol models have no cutoff (None).
valid_specs = {
    ("conservative", None, "omol"): "orb-v3-conservative-omol",
    ("direct", None, "omol"): "orb-v3-direct-omol",
    ("conservative", "inf", "omat"): "orb-v3-conservative-inf-omat",
    ("direct", "inf", "omat"): "orb-v3-direct-inf-omat",
    ("conservative", "20", "omat"): "orb-v3-conservative-20-omat",
    ("direct", "20", "omat"): "orb-v3-direct-20-omat",
    ("conservative", "inf", "mpa"): "orb-v3-conservative-inf-mpa",
    ("direct", "inf", "mpa"): "orb-v3-direct-inf-mpa",
    ("conservative", "20", "mpa"): "orb-v3-conservative-20-mpa",
    ("direct", "20", "mpa"): "orb-v3-direct-20-mpa",
}


class OrbV3(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["orb-v3"] = model_kind
    # The variant fields, in the order of orb-models' names
    # (orb-v3-<force_mode>-<cutoff>-<training_data>), which the variant names
    # follow.
    force_mode: Annotated[Literal["direct", "conservative"], Variant] = Field(
        default="conservative",
        description="Whether to use the direct or conservative force model",
    )
    cutoff: Annotated[Literal["inf", "20"] | None, Variant] = Field(
        default="inf",
        description="Effective cutoff to use. None for the OMol models, which have none.",
    )
    training_data: Annotated[Literal["omat", "mpa", "omol"], Variant] = Field(
        default="omat", description="Dataset used for training"
    )
    matmul_precision: Annotated[Literal["highest", "high"], Setting] = Field(
        default="highest",
        description=(
            "Float32 matrix multiplication on CUDA: 'highest' is strict float32, "
            "'high' allows TF32, which is faster and less precise. It applies "
            "only to f32 on cuda and has no effect otherwise."
        ),
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local orb-models checkpoint (a state dict, as written by "
            "orb-models' fine-tuning) for the architecture that force_mode, "
            "cutoff and training_data select."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def canonical_cutoff(cls, data):
        """OMol models have no cutoff: bring it to None, so that each
        checkpoint is one variant."""
        if isinstance(data, dict) and data.get("training_data") == "omol":
            if data.get("cutoff") is not None:
                warn(
                    "OMol models do not have a cutoff, but cutoff is set to "
                    f"{data['cutoff']}. It is ignored."
                )
            data = {**data, "cutoff": None}
        return data

    @model_validator(mode="after")
    def check_valid_spec(self):
        if (self.force_mode, self.cutoff, self.training_data) not in valid_specs:
            raise ValueError(
                "Invalid combination of force_mode, cutoff, and training_data: "
                f"{(self.force_mode, self.cutoff, self.training_data)}"
            )
        return self

    def get_key(self) -> str:
        return valid_specs[(self.force_mode, self.cutoff, self.training_data)]
