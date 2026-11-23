from atomforge_core.registry.model_manifest import ModelManifest

orb_v3_manifest = ModelManifest(
    kind="orb-v3",
    model_spec="atomforge_orb.orb_v3.spec:OrbV3",
    executor_cls="atomforge_orb.orb_v3.executor:OrbExecutor",
    supported_properties="atomforge_orb.orb_v3.definitions:OrbV3SupportedProperties",
    environment_factory_cls="atomforge_orb.orb_v3.environment:OrbV3EnvironmentFactory",
    metadata="atomforge_orb.orb_v3.definitions:OrbV3Metadata",
    resource_capabilities="atomforge_orb.orb_v3.definitions:OrbV3ResourceCapabilities",
    distribution=["atomforge_orb"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_orb.orb_v3.definitions:orb_v3_variant_info",
)
