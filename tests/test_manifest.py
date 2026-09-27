from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelManifestCase,
    ModelManifestContract,
    ModelRegistryContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelSinglePointRuntimeContract,
)


PLUGIN_SRC = Path(__file__).resolve().parents[1] / "src"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from atomforge_orb.orb_v2.manifest import orb_v2_manifest  # noqa: E402
from atomforge_orb.orb_v2.environment import (  # noqa: E402
    OrbV2EnvironmentFactory,
)
from atomforge_orb.orb_v2.spec import OrbV2  # noqa: E402
from atomforge_orb.orb_v3.manifest import orb_v3_manifest  # noqa: E402
from atomforge_orb.orb_v3.environment import (  # noqa: E402
    OrbV3EnvironmentFactory,
)
from atomforge_orb.orb_v3.spec import OrbV3  # noqa: E402

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def orb_v2_spec_factory(model_cls):
    return model_cls(d3=False, extra=None)


def orb_v3_spec_factory(model_cls):
    return model_cls(
        force_mode="conservative",
        training_data="omat",
        cutoff="inf",
    )


class TestOrbV2Manifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=orb_v2_manifest,
        entry_point_name="orb_v2",
        entry_point_package="atomforge-orb",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_orb.orb_v2.manifest:orb_v2_manifest"),
        model_spec_factory=orb_v2_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


class TestOrbV3Manifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=orb_v3_manifest,
        entry_point_name="orb_v3",
        entry_point_package="atomforge-orb",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_orb.orb_v3.manifest:orb_v3_manifest"),
        model_spec_factory=orb_v3_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def test_orb_v2_tested_profile_is_bounded_to_python_312():
    env = OrbV2EnvironmentFactory()(OrbV2(environment_profile="tested"))

    assert env.python == "<3.13,>=3.12"
    assert "orb-models==0.7.0" in env.requirements
    assert "torch>=2.8.0,<3.0.0" in env.requirements


def test_orb_v3_latest_profile_is_open_ended_and_deterministic():
    spec = OrbV3(environment_profile="latest")
    factory = OrbV3EnvironmentFactory()

    first = factory(spec)
    second = factory(spec)

    assert first == second
    assert first.python == ">=3.12"
    assert "orb-models>=0.7.0" in first.requirements
    assert "torch>=2.8.0" in first.requirements
    assert "ase>=3.25.0" in first.requirements


def test_orb_profiles_produce_distinct_environment_specs():
    factory = OrbV2EnvironmentFactory()

    tested = factory(OrbV2(environment_profile="tested"))
    latest = factory(OrbV2(environment_profile="latest"))

    assert tested.hash() != latest.hash()
