"""Topological molecular decomposition of periodic virial tensors and pressures.

Given atomic positions R, atomic forces F, total periodic virial W_tot, and cell h:
  W_intra = sum_M sum_{i in M} (r_i^{unwrapped} - R_M) (outer) F_i
  W_mol   = W_tot - W_intra
  P_mol   = Tr(W_mol) / (3 V)
where R_M is the mass-weighted center of mass of unwrapped molecule M.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

EV_A3_TO_KBAR = 1602.176634

# Standard covalent radii (Angstrom) and atomic masses (u) for CHNO systems
COVALENT_RADII_A = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
ATOMIC_MASSES = {1: 1.00794, 6: 12.0107, 7: 14.0067, 8: 15.9994}


def minimum_image_delta(
    delta: np.ndarray,
    cell: np.ndarray | None,
    pbc: bool = True,
) -> np.ndarray:
    """Apply periodic minimum-image convention to displacement vector(s) (..., 3)."""
    if not pbc or cell is None:
        return delta
    cell_arr = np.asarray(cell, dtype=np.float64)
    inv_cell = np.linalg.inv(cell_arr)
    frac = delta @ inv_cell
    frac -= np.round(frac)
    return frac @ cell_arr


def detect_molecules(
    positions: np.ndarray,
    numbers: Sequence[int],
    cell: np.ndarray | None = None,
    pbc: bool = True,
    scale: float = 1.25,
) -> list[list[int]]:
    """Detect covalently bonded molecules under periodic boundary conditions."""
    pos = np.asarray(positions, dtype=np.float64)
    z = np.asarray(numbers, dtype=np.int64)
    n = len(z)
    radii = np.array([COVALENT_RADII_A[int(zi)] for zi in z], dtype=np.float64)

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        if i + 1 >= n:
            continue
        diffs = minimum_image_delta(pos[i + 1 :] - pos[i], cell, pbc=pbc)
        dists = np.linalg.norm(diffs, axis=1)
        cutoffs = scale * (radii[i] + radii[i + 1 :])
        hits = np.where(dists <= cutoffs)[0]
        for h in hits:
            j = i + 1 + int(h)
            adj[i].append(j)
            adj[j].append(i)

    visited = [False] * n
    molecules: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        molecules.append(sorted(comp))
    return molecules


def unwrap_molecule_positions(
    positions: np.ndarray,
    numbers: Sequence[int],
    molecule: Sequence[int],
    cell: np.ndarray | None = None,
    pbc: bool = True,
    scale: float = 1.25,
) -> np.ndarray:
    """Unwrap one molecule across periodic boundaries via BFS spanning tree."""
    pos = np.asarray(positions, dtype=np.float64)
    z = np.asarray(numbers, dtype=np.int64)
    idx = list(molecule)
    m = len(idx)
    if m == 1 or not pbc or cell is None:
        return pos[idx].copy()

    sub_pos = pos[idx]
    sub_rad = np.array([COVALENT_RADII_A[int(z[k])] for k in idx], dtype=np.float64)
    unwrapped = np.zeros_like(sub_pos)
    placed = np.zeros(m, dtype=bool)
    unwrapped[0] = sub_pos[0]
    placed[0] = True
    q = deque([0])

    while q:
        u = q.popleft()
        for v in range(m):
            if placed[v]:
                continue
            dvec = minimum_image_delta(sub_pos[v] - sub_pos[u], cell, pbc=True)
            if float(np.linalg.norm(dvec)) <= scale * (sub_rad[u] + sub_rad[v]):
                unwrapped[v] = unwrapped[u] + dvec
                placed[v] = True
                q.append(v)

    # Fallback minimum-image relative to atom 0 if any non-bonded fragment was passed
    for v in range(m):
        if not placed[v]:
            unwrapped[v] = unwrapped[0] + minimum_image_delta(sub_pos[v] - sub_pos[0], cell, pbc=True)
    return unwrapped


def decompose_molecular_virial(
    positions: np.ndarray,
    numbers: Sequence[int],
    forces_eV_A: np.ndarray,
    total_virial_eV: np.ndarray,
    cell: np.ndarray,
    molecules: Sequence[Sequence[int]] | None = None,
    pbc: bool = True,
) -> dict[str, np.ndarray | float]:
    """Decompose total periodic virial W_tot into intramolecular W_intra and intermolecular W_mol.

    Sign convention:
      Positive hydrostatic pressure P = Tr(W) / (3 V) corresponds to compressive (outward) stress,
      matching standard VASP and DeePMD-kit virial sign conventions (W = -dE/d(epsilon)).
    """
    pos = np.asarray(positions, dtype=np.float64)
    z = np.asarray(numbers, dtype=np.int64)
    f = np.asarray(forces_eV_A, dtype=np.float64)
    w_tot = np.asarray(total_virial_eV, dtype=np.float64).reshape(3, 3)
    cell_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol_A3 = abs(float(np.linalg.det(cell_arr)))
    if vol_A3 <= 0.0:
        raise ValueError("Periodic cell must have positive volume.")

    mols = list(molecules) if molecules is not None else detect_molecules(pos, z, cell_arr, pbc=pbc)
    w_intra = np.zeros((3, 3), dtype=np.float64)
    mol_com_forces = np.zeros((len(mols), 3), dtype=np.float64)

    for mi, mol in enumerate(mols):
        idx = list(mol)
        r_unw = unwrap_molecule_positions(pos, z, idx, cell_arr, pbc=pbc)
        masses = np.array([ATOMIC_MASSES[int(z[k])] for k in idx], dtype=np.float64)
        r_com = np.sum(r_unw * masses[:, None], axis=0) / float(np.sum(masses))
        dr = r_unw - r_com[None, :]
        fm = f[idx]
        # Intramolecular virial contribution under compression-positive stress (F_i = -dE/dr_i):
        # W_intra = +sum_{i in M} (r_i - R_M) (x) F_i, subtracted from W_tot to isolate W_mol.
        w_intra += dr.T @ fm
        mol_com_forces[mi] = np.sum(fm, axis=0)

    w_intra = 0.5 * (w_intra + w_intra.T)
    w_tot_sym = 0.5 * (w_tot + w_tot.T)
    w_mol = w_tot_sym - w_intra

    p_tot_kbar = float(np.trace(w_tot_sym) / (3.0 * vol_A3) * EV_A3_TO_KBAR)
    p_intra_kbar = float(np.trace(w_intra) / (3.0 * vol_A3) * EV_A3_TO_KBAR)
    p_mol_kbar = float(np.trace(w_mol) / (3.0 * vol_A3) * EV_A3_TO_KBAR)

    return {
        "W_tot_eV": w_tot_sym,
        "W_intra_eV": w_intra,
        "W_mol_eV": w_mol,
        "P_tot_kbar": p_tot_kbar,
        "P_intra_kbar": p_intra_kbar,
        "P_mol_kbar": p_mol_kbar,
        "mol_com_forces_eV_A": mol_com_forces,
        "n_molecules": len(mols),
    }
