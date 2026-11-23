import os
from pathlib import Path
import shutil
import urllib.request

from atomforge_core.model.weights import LocalWeights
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
from atomforge_orb.orb_v3.definitions import checkpoint_url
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


CHECKPOINT_CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "atomforge-orb-tests"
)


def _download(url: str) -> Path:
    target = CHECKPOINT_CACHE / url.rsplit("/", 1)[-1]
    if not target.is_file():
        CHECKPOINT_CACHE.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
    return target


def orb_v3_local_weights(spec, directory: Path) -> LocalWeights:
    """The variant's own pretrained checkpoint, as a local file: what
    fine-tuning with orb-models writes, without the fine-tuning."""
    source = _download(checkpoint_url(spec.get_key()))
    target = directory / source.name
    shutil.copyfile(source, target)
    return LocalWeights(target)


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
        local_weights_factory=orb_v3_local_weights,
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


def test_orb_v2_variants_load_orb_models_keys():
    # get_key() once returned names orb-models does not have for the sm, xs
    # and mptraj-only checkpoints (orb-d3-v2-sm, ...), which failed on load.
    assert {spec.get_key() for spec in OrbV2.variants()} == {
        "orb-v2",
        "orb-d3-v2",
        "orb-d3-sm-v2",
        "orb-d3-xs-v2",
        "orb-mptraj-only-v2",
    }


def test_orb_v3_has_one_variant_per_checkpoint():
    keys = [spec.get_key() for spec in OrbV3.variants()]

    assert len(keys) == len(set(keys)) == 10


def test_orb_v3_omol_ignores_the_cutoff():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert OrbV3(training_data="omol").cutoff is None
