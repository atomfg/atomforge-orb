"""The translation of atomforge's resources into orb's device and precision
names. Runs on the host, without torch, and covers CUDA, which CI cannot run."""

import pytest

from atomforge_core.resources.resource_models import ResolvedResources

from atomforge_orb.orb_v3.definitions import OrbV3ResourceCapabilities
from atomforge_orb.resource_resolution import _get_device, _get_precision


def resolved(accelerator, precision):
    return ResolvedResources(accelerator=accelerator, precision=precision)


@pytest.mark.parametrize(
    ("accelerator", "precision", "matmul_precision", "expected"),
    [
        ("cpu", "f64", "highest", "float64"),
        ("cuda", "f64", "high", "float64"),
        ("cpu", "f32", "highest", "float32-highest"),
        ("cuda", "f32", "highest", "float32-highest"),
        # TF32 only where it means TF32: f32 on CUDA.
        ("cuda", "f32", "high", "float32-high"),
        ("cpu", "f32", "high", "float32-highest"),
    ],
)
def test_orb_precision(accelerator, precision, matmul_precision, expected):
    assert (
        _get_precision(resolved(accelerator, precision), matmul_precision) == expected
    )


@pytest.mark.parametrize(
    ("accelerator", "expected"), [("cpu", "cpu"), ("cuda", "cuda")]
)
def test_orb_device(accelerator, expected):
    assert _get_device(resolved(accelerator, "f32")) == expected


def test_every_declared_pair_has_a_translation():
    for accelerator, precision in OrbV3ResourceCapabilities.pairs():
        _get_device(resolved(accelerator, precision))
        _get_precision(resolved(accelerator, precision))
