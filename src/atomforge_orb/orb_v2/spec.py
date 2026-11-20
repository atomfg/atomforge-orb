from typing import Literal

from atomforge_core.model.spec import ModelSpec

from atomforge_orb.orb_v2.definitions import model_kind
from pydantic import Field, model_validator


class OrbV2(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["orb-v2"] = model_kind
    d3: bool = Field(
        default=False, description="Whether D3 corrections are included in the model."
    )
    extra: Literal["sm", "xs", "mptraj_only"] | None = Field(
        default=None,
        description="Extra specifier to choose between 'sm', 'xs' and 'mptraj_only' variants",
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
        if self.extra == "mptraj_only" and self.d3:
            raise ValueError(
                "The 'mptraj_only' variant does not include D3 corrections, so d3 must be set to False."
            )
        if self.extra in ["sm", "xs"] and not self.d3:
            raise ValueError(
                f"The '{self.extra}' variant includes D3 corrections, so d3 must be set to True."
            )
        return self

    def get_key(self) -> str:
        if self.d3 is False and self.extra is None:
            return "orb-v2"
        elif self.extra == "sm" and self.d3 is True:
            return "orb-d3-v2-sm"
        elif self.extra == "xs" and self.d3 is True:
            return "orb-d3-v2-xs"
        elif self.extra == "mptraj_only" and self.d3 is False:
            return "orb-v2-mptraj-only"
        elif self.extra is None and self.d3 is True:
            return "orb-d3-v2"
        else:
            # This should not occur due to the validation above, but we include it for completeness
            raise ValueError(
                f"Invalid combination of d3 and extra: d3={self.d3}, extra={self.extra}"
            )
