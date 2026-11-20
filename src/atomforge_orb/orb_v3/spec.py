from typing import Literal

from atomforge_core.model.spec import ModelSpec

from atomforge_orb.orb_v3.definitions import model_kind

from pydantic import model_validator, Field
from warnings import warn

valid_specs = {
    # OMOL models
    ("conservative", "inf", "omol"): "orb-v3-conservative-omol",
    ("direct", "inf", "omol"): "orb-v3-direct-omol",
    ("conservative", "20", "omol"): "orb-v3-conservative-omol",
    ("direct", "20", "omol"): "orb-v3-direct-omol",
    ("conservative", None, "omol"): "orb-v3-conservative-omol",
    ("direct", None, "omol"): "orb-v3-direct-omol",
    # OMAT models
    ("conservative", "inf", "omat"): "orb-v3-conservative-inf-omat",
    ("direct", "inf", "omat"): "orb-v3-direct-inf-omat",
    ("conservative", "20", "omat"): "orb-v3-conservative-20-omat",
    ("direct", "20", "omat"): "orb-v3-direct-20-omat",
    # MPA models
    ("conservative", "inf", "mpa"): "orb-v3-conservative-inf-mpa",
    ("direct", "inf", "mpa"): "orb-v3-direct-inf-mpa",
    ("conservative", "20", "mpa"): "orb-v3-conservative-20-mpa",
    ("direct", "20", "mpa"): "orb-v3-direct-20-mpa",
}


class OrbV3(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["orb-v3"] = model_kind
    force_mode: Literal["direct", "conservative"] = Field(
        default="conservative",
        description="Whether to use the direct or conservative force model",
    )
    training_data: Literal["omat", "mpa", "omol"] = Field(
        default="omat", description="Dataset used for training"
    )
    cutoff: Literal["inf", "20"] | None = Field(
        default="inf", description="Effective cutoff to use"
    )
    matmul_precision: Literal["highest", "high"] = Field(
        default="highest",
        description=(
            "Float32 matrix multiplication on CUDA: 'highest' is strict float32, "
            "'high' allows TF32, which is faster and less precise. It applies "
            "only to f32 on cuda and has no effect otherwise."
        ),
    )

    @model_validator(mode="after")
    def check_valid_spec(self):
        if (self.force_mode, self.cutoff, self.training_data) not in valid_specs:
            raise ValueError(
                f"Invalid combination of force_mode, cutoff, and training_data: {(self.force_mode, self.cutoff, self.training_data)}"
            )

        if self.training_data == "omol" and self.cutoff in ["20", "inf"]:
            warn(
                f"OMOL models do not have a real cutoff, but the cutoff parameter is set to {self.cutoff}. This parameter will be ignored."
            )

        return self

    def get_key(self) -> str:
        return valid_specs[(self.force_mode, self.cutoff, self.training_data)]
