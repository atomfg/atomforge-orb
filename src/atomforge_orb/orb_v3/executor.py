from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_orb.orb_v3.spec import OrbV3
from atomforge_orb.resource_resolution import (
    _torch_state,
    _get_device,
    _get_precision,
)


class OrbExecutor(ModelExecutor[OrbV3]):
    def __init__(self, spec: OrbV3, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from orb_models.forcefield.pretrained import ORB_PRETRAINED_MODELS

        device = _get_device(resolved_resources)
        precision = _get_precision(resolved_resources, spec.matmul_precision)
        _model_func = ORB_PRETRAINED_MODELS[spec.get_key()]
        if spec.weights is None:
            orbff, atoms_adapter = _model_func(device=device, precision=precision)
        else:
            # A state dict for the architecture the variant fields select;
            # atomforge has checked its hash.
            orbff, atoms_adapter = _model_func(
                weights_path=str(spec.weights.path),
                device=device,
                precision=precision,
            )
        import torch

        # Loading set torch's process-wide default dtype and float32 matmul
        # precision for this session; compute() sets them again each call.
        self._dtype = torch.get_default_dtype()
        self._matmul_precision = torch.get_float32_matmul_precision()

        self.orbff = orbff
        self.atoms_adapter = atoms_adapter
        self._direct = spec.force_mode == "direct"
        self._spin_charge = spec.training_data == "omol"

    def _convert_to_graph(self, structure: StructureData):
        from ase.atoms import Atoms

        atoms = Atoms(**structure.to_ase_dict())

        if self._spin_charge:
            atoms.info["spin"] = (
                structure.spin_multiplicity
                if structure.spin_multiplicity is not None
                else 1
            )
            atoms.info["charge"] = (
                structure.charge if structure.charge is not None else 0
            )

        graph = self.atoms_adapter.from_ase_atoms(atoms)
        return graph

    def _extract_stress(self, result, properties: frozenset[Property]):
        import numpy as np

        if Property.STRESS not in properties:
            return None

        if not self._direct:
            stress = result["grad_stress"].detach().cpu().numpy().squeeze()
        elif self._direct:
            stress = result["stress"].detach().cpu().numpy().squeeze()

        # Convert from Voigt to 3x3 matrix
        stress_matrix = np.array(
            [
                [stress[0], stress[5], stress[4]],
                [stress[5], stress[1], stress[3]],
                [stress[4], stress[3], stress[2]],
            ]
        )

        return stress_matrix.astype(np.float64)

    def _extract_forces(self, result, properties: frozenset[Property]):
        import numpy as np

        if Property.FORCES not in properties:
            return None

        if not self._direct:
            forces = result["grad_forces"]
        elif self._direct:
            forces = result["forces"]

        # ModelResult holds float64 arrays whatever dtype the model ran in;
        # astype copies, so the result does not share memory with torch.
        return forces.detach().cpu().numpy().astype(np.float64)

    def _extract_energy(self, result, properties: frozenset[Property]):
        if Property.ENERGY not in properties:
            return None

        energy = float(result["energy"].item())
        return energy

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:

        with _torch_state(self._dtype, self._matmul_precision):
            graph = self._convert_to_graph(structure)
            # predict() adds the per-element reference energies to the
            # energy head; the forward pass alone does not.
            result = self.orbff.predict(graph)

        forces = self._extract_forces(result, properties)
        stress = self._extract_stress(result, properties)
        energy = self._extract_energy(result, properties)

        return ModelResult(
            energy=energy,
            forces=forces,
            stress=stress,
        )


if __name__ == "__main__":
    from atomforge_core.property import Property
    from atomforge_core.resources.resource_models import ResolvedResources
    from rich import print

    structure = StructureData(
        positions=[[0, 0, 0], [0, 0, 1]],
        numbers=[1, 1],
        cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]],
        pbc=[True, True, True],
        spin_multiplicity=1,
        charge=10,
    )

    resolved_resources = ResolvedResources(accelerator="cpu", precision="f32")

    spec = OrbV3(training_data="omol", force_mode="direct", cutoff=None)
    executor = OrbExecutor(spec, resolved_resources)

    result = executor.compute(
        structure, properties=frozenset([Property.ENERGY, Property.FORCES])
    )
    print(result)
