from atomforge_core.registry.model_manifest import ModelManifest

orb_v2_manifest = ModelManifest(
    kind="orb-v2",
    model_spec="atomforge_orb.orb_v2.spec:OrbV2",
    executor_cls="atomforge_orb.orb_v2.executor:OrbExecutor",
    supported_properties="atomforge_orb.orb_v2.definitions:OrbV2SupportedProperties",
    environment_factory_cls="atomforge_orb.orb_v2.environment:OrbV2EnvironmentFactory",
    metadata="atomforge_orb.orb_v2.definitions:OrbV2Metadata",
    resource_capabilities="atomforge_orb.orb_v2.definitions:OrbV2ResourceCapabilities",
    distribution=["atomforge_orb"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_orb.orb_v2.definitions:orb_v2_variant_info",
)
