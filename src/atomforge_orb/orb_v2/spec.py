from typing import Annotated, Literal

from pydantic import Field, model_validator

from atomforge_core.model.spec import ModelSpec, Setting, Variant

from atomforge_orb.orb_v2.definitions import model_kind

# orb-models' pretrained keys, and the variant names atomforge gives them, by
# (d3, extra).
_KEYS = {
    (False, None): ("orb-v2", "base"),
    (True, None): ("orb-d3-v2", "d3"),
    (True, "sm"): ("orb-d3-sm-v2", "d3-sm"),
    (True, "xs"): ("orb-d3-xs-v2", "d3-xs"),
    (False, "mptraj_only"): ("orb-mptraj-only-v2", "mptraj-only"),
}


class OrbV2(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["orb-v2"] = model_kind
    d3: Annotated[bool, Variant] = Field(
        default=False, description="Whether D3 corrections are included in the model."
    )
    extra: Annotated[Literal["sm", "xs", "mptraj_only"] | None, Variant] = Field(
        default=None,
        description="Extra specifier to choose between 'sm', 'xs' and 'mptraj_only' variants",
    )
    matmul_precision: Annotated[Literal["highest", "high"], Setting] = Field(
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

    @property
    def variant_name(self) -> str:
        return _KEYS[(self.d3, self.extra)][1]

    def get_key(self) -> str:
        return _KEYS[(self.d3, self.extra)][0]
