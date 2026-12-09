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


def test_every_variant_declares_elements_1_to_117_and_no_mixed_pbc():
    from atomforge_core.elements import symbol

    from atomforge_orb.orb_v2.definitions import orb_v2_variant_info
    from atomforge_orb.orb_v2.spec import OrbV2

    expected = frozenset(symbol(z) for z in range(1, 118))
    infos = [orb_v2_variant_info(s) for s in OrbV2.variants()]
    infos += [orb_v3_variant_info(s) for s in OrbV3.variants()]
    for info in infos:
        assert info.elements == expected
        assert info.periodicity == frozenset({"periodic", "isolated"})
