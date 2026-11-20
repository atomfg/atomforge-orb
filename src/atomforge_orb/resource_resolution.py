from contextlib import contextmanager

from atomforge_core.resources.resource_models import ResolvedResources


def _get_device(resolved_resources: ResolvedResources):
    if resolved_resources.accelerator == "cuda":
        return "cuda"
    elif resolved_resources.accelerator == "mps":
        return "mps"
    else:
        return "cpu"


def _get_precision(resolved_resources: ResolvedResources):
    if resolved_resources.precision == "f64":
        return "float64"
    elif resolved_resources.precision == "f32":
        return "float32-high"
    else:
        raise ValueError(f"Unsupported precision: {resolved_resources.precision}")


@contextmanager
def _default_dtype(dtype):
    """Run with torch's default dtype set to ``dtype`` and restore it after.

    orb-models sets the process-wide default dtype when a model loads, and its
    atoms adapter builds input tensors with that default. A worker keeps one
    model session per precision, so a session loaded at f32 would otherwise
    build f64 inputs once an f64 session has loaded after it.
    """
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
