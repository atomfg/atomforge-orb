from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData
from atomforge_core.structure_support import UnsupportedStructureError

from atomforge_orb.orb_v2.spec import OrbV2
from atomforge_orb.resource_resolution import (
    _get_device,
    _get_precision,
    _torch_state,
)


class OrbExecutor(ModelExecutor[OrbV2]):
    def __init__(self, spec: OrbV2, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from orb_models.forcefield.pretrained import ORB_PRETRAINED_MODELS

        device = _get_device(resolved_resources)
        precision = _get_precision(resolved_resources, spec.matmul_precision)
        _model_func = ORB_PRETRAINED_MODELS[spec.get_key()]
        orbff, atoms_adapter = _model_func(device=device, precision=precision)
        import torch

        # Loading set torch's process-wide default dtype and float32 matmul
        # precision for this session; compute() sets them again each call.
        self._dtype = torch.get_default_dtype()
        self._matmul_precision = torch.get_float32_matmul_precision()

        self.orbff = orbff
        self.atoms_adapter = atoms_adapter

    def _convert_to_graph(self, structure: StructureData):
        from ase.atoms import Atoms

        atoms = Atoms(**structure.to_ase_dict())
        graph = self.atoms_adapter.from_ase_atoms(atoms)
        return graph

    def _extract_forces(self, result, properties: frozenset[Property]):
        import numpy as np

        if Property.FORCES not in properties:
            return None

        forces = result["forces"]
        # ModelResult holds float64 arrays whatever dtype the model ran in;
        # astype copies, so the result does not share memory with torch.
        return forces.detach().cpu().numpy().astype(np.float64)

    def _extract_stress(self, result, properties: frozenset[Property]):
        import numpy as np

        if Property.STRESS not in properties:
            return None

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

    def _extract_energy(self, result, properties: frozenset[Property]):
        if Property.ENERGY not in properties:
            return None

        energy = float(result["energy"].item())
        return energy

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        if Property.STRESS in properties and not all(structure.pbc):
            # orb-models returns a zero stress for an isolated structure.
            raise UnsupportedStructureError(
                "stress needs a structure periodic in all three directions"
            )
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
