"""Orb's declared structure support: only the OMol25 models read charge and
spin."""

from atomforge_orb.orb_v3.definitions import orb_v3_variant_info
from atomforge_orb.orb_v3.spec import OrbV3


def test_only_omol_variants_read_charge_and_spin():
    for spec in OrbV3.variants():
        info = orb_v3_variant_info(spec)
        reads = spec.training_data == "omol"
        assert info.reads_charge is reads, spec.variant_id
        assert info.reads_spin is reads, spec.variant_id
