from contextlib import contextmanager

from atomforge_core.resources.resource_models import ResolvedResources


def _get_device(resolved_resources: ResolvedResources):
    if resolved_resources.accelerator == "cuda":
        return "cuda"
    elif resolved_resources.accelerator == "mps":
        return "mps"
    else:
        return "cpu"


def _get_precision(
    resolved_resources: ResolvedResources, matmul_precision: str = "highest"
) -> str:
    """orb's precision string.

    atomforge's f32 is strict float32, orb's "float32-highest". The spec's
    matmul_precision="high" selects orb's "float32-high" (TF32 matrix
    multiplication), but only on CUDA, the only backend where it means TF32.
    """
    if resolved_resources.precision == "f64":
        return "float64"
    elif resolved_resources.precision == "f32":
        if matmul_precision == "high" and resolved_resources.accelerator == "cuda":
            return "float32-high"
        return "float32-highest"
    else:
        raise ValueError(f"Unsupported precision: {resolved_resources.precision}")


@contextmanager
def _torch_state(dtype, matmul_precision: str):
    """Run with torch's default dtype and float32 matmul precision set, and
    restore both after.

    orb-models sets both process-wide when a model loads, and does not restore
    them; its atoms adapter builds input tensors with the default dtype. A
    worker keeps one model session per spec and precision, so a session would
    otherwise run with the settings of whichever session loaded last.
    """
    import torch

    previous_dtype = torch.get_default_dtype()
    previous_matmul = torch.get_float32_matmul_precision()
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision(matmul_precision)
    try:
        yield
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_float32_matmul_precision(previous_matmul)
