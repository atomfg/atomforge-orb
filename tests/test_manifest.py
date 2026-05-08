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
from atomforge_orb.orb_v3.manifest import orb_v3_manifest  # noqa: E402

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
        expected_entry_point_target=(
            "atomforge_orb.orb_v2.manifest:orb_v2_manifest"
        ),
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
        expected_entry_point_target=(
            "atomforge_orb.orb_v3.manifest:orb_v3_manifest"
        ),
        model_spec_factory=orb_v3_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )
