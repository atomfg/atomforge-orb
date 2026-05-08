from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

requirements = ["orb-models>=0.6.2", "torch>=2.8.0, <3.0.0", "ase>=3.25.0,<4"]

OrbV3EnvironmentFactory = environment_factory_from_callable(
    lambda spec: EnvironmentSpec(
        name=spec.kind,
        python=">=3.12",
        requirements=requirements,
    ),
    DependencySummary(base_requirements=requirements, python=">=3.12"),
)
