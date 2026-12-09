from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

# The versions tests/orb_values.json was recorded with.
tested_requirements = ("orb-models==0.7.0", "torch==2.15.0", "ase==3.29.0")
latest_requirements = ("orb-models>=0.7.0", "torch>=2.8.0", "ase>=3.25.0")
environment_profiles = {
    "tested": EnvironmentSpec(
        name="orb-v3", python=">=3.12,<3.13", requirements=tested_requirements
    ),
    # Below 3.13: orb-models (0.7.0) pins dm-tree==0.1.8, which has wheels
    # only up to CPython 3.12 and needs CMake to build from source.
    "latest": EnvironmentSpec(
        name="orb-v3", python=">=3.12,<3.13", requirements=latest_requirements
    ),
}

OrbV3EnvironmentFactory = environment_factory_from_callable(
    lambda spec: environment_profiles[spec.environment_profile],
    DependencySummary(
        possible_requirements=tested_requirements + latest_requirements,
        possible_python=(">=3.12,<3.13",),
    ),
)
