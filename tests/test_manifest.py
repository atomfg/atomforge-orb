from pathlib import Path

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelManifestCase,
    ModelPhysics,
    ModelPluginContract,
)


PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

from atomforge_orb.orb_v2.manifest import orb_v2_manifest
from atomforge_orb.orb_v2.environment import (
    OrbV2EnvironmentFactory,
)
from atomforge_orb.orb_v2.spec import OrbV2
from atomforge_orb.orb_v3.manifest import orb_v3_manifest
from atomforge_orb.orb_v3.environment import (
    OrbV3EnvironmentFactory,
)
from atomforge_orb.orb_v3.spec import OrbV3

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def orb_v2_spec_factory(model_cls):
    return model_cls(d3=False, extra=None)


def orb_v3_spec_factory(model_cls):
    return model_cls(
        force_mode="conservative",
        training_data="omat",
        cutoff="inf",
    )


class TestOrbV2Manifest(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=orb_v2_manifest,
        entry_point_name="orb_v2",
        entry_point_package="atomforge-orb",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_orb.orb_v2.manifest:orb_v2_manifest"),
        model_spec_factory=orb_v2_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
        # orb v2 predicts forces directly, and learns rotational symmetry
        # from data rather than by construction.
        physics=ModelPhysics(conservative_forces=False, rotation_invariant=False),
    )


class TestOrbV3Manifest(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=orb_v3_manifest,
        entry_point_name="orb_v3",
        entry_point_package="atomforge-orb",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_orb.orb_v3.manifest:orb_v3_manifest"),
        model_spec_factory=orb_v3_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
        # Conservative mode, but rotational symmetry is learned from data
        # rather than built in.
        physics=ModelPhysics(rotation_invariant=False),
    )


def test_orb_v2_tested_profile_is_bounded_to_python_312():
    env = OrbV2EnvironmentFactory()(OrbV2(environment_profile="tested"))

    assert env.python == "<3.13,>=3.12"
    assert "orb-models==0.7.0" in env.requirements
    assert "torch>=2.8.0,<3.0.0" in env.requirements


def test_orb_v3_latest_profile_is_capped_below_python_313_and_deterministic():
    spec = OrbV3(environment_profile="latest")
    factory = OrbV3EnvironmentFactory()

    first = factory(spec)
    second = factory(spec)

    assert first == second
    assert first.python == "<3.13,>=3.12"
    assert "orb-models>=0.7.0" in first.requirements
    assert "torch>=2.8.0" in first.requirements
    assert "ase>=3.25.0" in first.requirements


def test_orb_profiles_produce_distinct_environment_specs():
    factory = OrbV2EnvironmentFactory()

    tested = factory(OrbV2(environment_profile="tested"))
    latest = factory(OrbV2(environment_profile="latest"))

    assert tested.hash() != latest.hash()


def test_orb_v2_latest_profile_is_capped_below_python_313():
    env = OrbV2EnvironmentFactory()(OrbV2(environment_profile="latest"))

    assert env.python == "<3.13,>=3.12"
