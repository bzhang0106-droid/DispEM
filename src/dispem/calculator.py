"""Standalone ASE Calculator for DispEM (Short-Range DeepPot NN + Analytical PBE-D3(BJ)).

Usage:
    from ase.io import read
    from dispem import DispEMCalculator

    atoms = read("structure.cif")
    atoms.calc = DispEMCalculator("models/DispEM_NN_final.pb")
    energy_eV = atoms.get_potential_energy()
    forces_eV_A = atoms.get_forces()
    stress_eV_A3 = atoms.get_stress()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .d3bj import DFTD3BJCalculator
from .virial import decompose_molecular_virial

TYPE_MAP_ORDER = ("C", "H", "N", "O")
Z_TO_DP_TYPE = {6: 0, 1: 1, 7: 2, 8: 3}

try:
    from ase.calculators.calculator import Calculator, all_changes
except ImportError:  # pragma: no cover
    Calculator = object  # type: ignore
    all_changes = ["positions", "numbers", "cell", "pbc"]


class DispEMCalculator(Calculator):
    """Conservative ASE calculator evaluating E_DispEM = E_NN(6 A) + E_D3(BJ)(10-12 A smooth tail)."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        pb_path: str | Path,
        d3_mode: str = "smooth_tail",
        r_on_A: float = 10.0,
        r_cut_A: float = 12.0,
        cn_on_A: float = 8.0,
        cn_cut_A: float = 10.0,
        skin_A: float = 1.5,
        use_verlet: bool = True,
        **kwargs,
    ):
        if Calculator is not object:
            super().__init__(**kwargs)
        self.pb_path = str(Path(pb_path).resolve())
        try:
            from deepmd.infer import DeepPot
        except ImportError as exc:
            raise ImportError(
                "deepmd-kit is required to run DispEMCalculator. "
                "Install with `pip install deepmd-kit` (tested on DeePMD-kit 2.2)."
            ) from exc

        self.dp = DeepPot(self.pb_path)
        self.d3 = DFTD3BJCalculator(
            mode=d3_mode,
            r_on_A=r_on_A,
            r_cut_A=r_cut_A,
            cn_on_A=cn_on_A,
            cn_cut_A=cn_cut_A,
            skin_A=skin_A,
            use_verlet=use_verlet,
        )
        self.results: dict = {}

    def evaluate_raw(
        self,
        positions: np.ndarray,
        numbers: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (energy_eV, forces_eV_A, total_virial_eV) directly from NumPy arrays."""
        pos = np.asarray(positions, dtype=np.float64)
        z = np.asarray(numbers, dtype=np.int64)
        atype = [Z_TO_DP_TYPE[int(zi)] for zi in z]

        coords = pos.reshape(1, -1)
        cells = np.asarray(cell, dtype=np.float64).reshape(1, 9) if (pbc and cell is not None) else None
        e_nn, f_nn, v_nn = self.dp.eval(coords, cells, atype)
        e_nn_f = float(np.asarray(e_nn).reshape(-1)[0])
        f_nn_a = np.asarray(f_nn, dtype=np.float64).reshape(len(z), 3)
        w_nn = np.asarray(v_nn, dtype=np.float64).reshape(3, 3)

        e_d3, f_d3, w_d3 = self.d3.evaluate(pos, z, cell=cell, pbc=pbc)
        return float(e_nn_f + e_d3), f_nn_a + f_d3, 0.5 * ((w_nn + w_d3) + (w_nn + w_d3).T)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if Calculator is not object:
            super().calculate(atoms, properties, system_changes)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        pbc = bool(np.any(atoms.get_pbc()))
        cell = np.asarray(atoms.get_cell().array, dtype=np.float64) if pbc else None

        e_tot, f_tot, w_tot = self.evaluate_raw(pos, z, cell=cell, pbc=pbc)
        self.results["energy"] = e_tot
        self.results["forces"] = f_tot
        self.results["virial_eV"] = w_tot

        if pbc and cell is not None:
            vol = abs(float(np.linalg.det(cell)))
            # ASE stress convention: sigma = -W / V in Voigt order [xx, yy, zz, yz, xz, xy]
            s_mat = -w_tot / vol
            self.results["stress"] = np.array(
                [s_mat[0, 0], s_mat[1, 1], s_mat[2, 2], s_mat[1, 2], s_mat[0, 2], s_mat[0, 1]],
                dtype=np.float64,
            )
            decomp = decompose_molecular_virial(pos, z, f_tot, w_tot, cell, pbc=True)
            self.results["P_tot_kbar"] = decomp["P_tot_kbar"]
            self.results["P_mol_kbar"] = decomp["P_mol_kbar"]
        else:
            self.results["stress"] = np.zeros(6, dtype=np.float64)
