from atomforge_core.resources.resource_models import ResolvedResources


def _get_device(resolved_resources: ResolvedResources):
    if resolved_resources.accelerator == "gpu":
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
