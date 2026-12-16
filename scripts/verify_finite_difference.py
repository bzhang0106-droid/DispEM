#!/usr/bin/env python3
"""Verify DispEM model checksum, analytical PBE-D3(BJ) finite differences, and molecular virial decomposition."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dispem.d3bj import DFTD3BJCalculator  # noqa: E402
from dispem.virial import decompose_molecular_virial, detect_molecules  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_d3_fd(
    calc: DFTD3BJCalculator,
    x: np.ndarray,
    z: np.ndarray,
    cell: np.ndarray | None,
    pbc: bool,
    eps: float = 1.0e-5,
) -> dict[str, float]:
    e0, f0, w0 = calc.evaluate(x, z, cell=cell, pbc=pbc)
    h = 1.0e-5
    max_f_err = 0.0
    for ai in range(len(z)):
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[ai, d] += h
            xm[ai, d] -= h
            ep, _, _ = calc.evaluate(xp, z, cell=cell, pbc=pbc)
            em, _, _ = calc.evaluate(xm, z, cell=cell, pbc=pbc)
            f_fd = -(ep - em) / (2.0 * h)
            max_f_err = max(max_f_err, abs(float(f0[ai, d]) - f_fd))

    max_w_err = 0.0
    if pbc and cell is not None:
        for a in range(3):
            for b in range(a, 3):
                e_mat = np.zeros((3, 3), dtype=np.float64)
                if a == b:
                    e_mat[a, a] = eps
                else:
                    e_mat[a, b] = 0.5 * eps
                    e_mat[b, a] = 0.5 * eps
                ip = np.eye(3) + e_mat
                im = np.eye(3) - e_mat
                ep, _, _ = calc.evaluate(x @ ip.T, z, cell=cell @ ip.T, pbc=True)
                em, _, _ = calc.evaluate(x @ im.T, z, cell=cell @ im.T, pbc=True)
                w_fd = -(ep - em) / (2.0 * eps)
                max_w_err = max(max_w_err, abs(float(w0[a, b]) - w_fd))
    return {"energy_eV": e0, "max_force_fd_err_eV_A": max_f_err, "max_virial_fd_err_eV": max_w_err}


def main() -> None:
    cfg = json.loads((REPO_ROOT / "models/dispem_d3bj_config.json").read_text(encoding="utf-8"))
    pb_path = REPO_ROOT / "models/DispEM_NN_final.pb"
    pb_sha = sha256_file(pb_path)
    assert pb_sha == cfg["nn_pb_sha256"], f"Model SHA-256 mismatch: {pb_sha} != {cfg['nn_pb_sha256']}"

    # 1. Analytical PBE-D3(BJ) force & virial finite-difference checks
    cell = np.array([[6.20, 0.35, -0.20], [0.25, 5.85, 0.40], [-0.15, 0.30, 6.10]], dtype=np.float64)
    z = np.array([6, 1, 7, 8, 6, 1, 7, 8], dtype=np.int64)
    x = np.array(
        [
            [0.40, 0.60, 0.50],
            [1.48, 0.72, 0.65],
            [2.10, 1.85, 1.15],
            [3.12, 2.35, 1.80],
            [4.55, 3.80, 3.60],
            [5.60, 4.10, 3.85],
            [2.60, 4.50, 4.70],
            [7.15, -0.45, 5.20],
        ],
        dtype=np.float64,
    )

    c_sm = DFTD3BJCalculator(mode="smooth_tail", r_on_A=10.0, r_cut_A=12.0, cn_on_A=8.0, cn_cut_A=10.0, use_verlet=False)
    fd_sm = check_d3_fd(c_sm, x, z, cell, pbc=True)
    assert fd_sm["max_force_fd_err_eV_A"] < 1.0e-9, fd_sm
    assert fd_sm["max_virial_fd_err_eV"] < 1.0e-8, fd_sm

    fd_np = check_d3_fd(c_sm, x, z, None, pbc=False)
    assert fd_np["max_force_fd_err_eV_A"] < 1.0e-9, fd_np

    c_ex = DFTD3BJCalculator(mode="vasp_exact", use_verlet=False)
    fd_ex = check_d3_fd(c_ex, x, z, cell, pbc=True, eps=1.0e-7)
    assert fd_ex["max_force_fd_err_eV_A"] < 1.0e-9, fd_ex
    assert fd_ex["max_virial_fd_err_eV"] < 1.0e-7, fd_ex

    # 2. Topological molecular virial decomposition check (two covalent dimers in periodic box)
    cell_m = np.diag([10.0, 10.0, 10.0])
    z_m = np.array([6, 8, 6, 8], dtype=np.int64)
    x_m = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [6.0, 5.0, 5.0], [7.2, 5.0, 5.0]], dtype=np.float64)
    mols = detect_molecules(x_m, z_m, cell_m, pbc=True)
    assert mols == [[0, 1], [2, 3]], f"Unexpected molecule detection: {mols}"

    # Purely intramolecular opposite forces on bond (0,1) should produce W_mol == 0!
    f_intra = np.array([[-1.0, 0.0, 0.0], [+1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    w_tot_pure_intra = np.zeros((3, 3))
    w_tot_pure_intra[0, 0] = 1.2  # (x1 - x0) * (+1.0) = 1.2 eV
    dec = decompose_molecular_virial(x_m, z_m, f_intra, w_tot_pure_intra, cell_m, molecules=mols, pbc=True)
    assert abs(float(dec["P_mol_kbar"])) < 1.0e-12, dec
    assert np.allclose(dec["W_intra_eV"] + dec["W_mol_eV"], dec["W_tot_eV"], atol=1.0e-12)

    # 3. Pure-Python integrity check on raw 529-frame training + 34-frame validation .extxyz & 98 pairs CSV
    def _scan_extxyz(path: Path) -> tuple[int, int, int, set[str]]:
        lines = path.read_text(encoding="utf-8").splitlines()
        i, n_frames, n_vtot, n_wmol = 0, 0, 0, 0
        gshas: set[str] = set()
        while i < len(lines):
            nat = int(lines[i].strip())
            hdr = lines[i + 1]
            m_sha = re.search(r"geometry_sha256=([0-9a-f]{64})", hdr)
            assert m_sha is not None, f"Missing geometry_sha256 in {path.name} frame {n_frames + 1}"
            gshas.add(m_sha.group(1))
            if "supervise_virial_tot=T" in hdr:
                n_vtot += 1
            if "supervise_virial_mol=T" in hdr:
                n_wmol += 1
            i += 2 + nat
            n_frames += 1
        assert i == len(lines), f"Truncated extxyz in {path.name}"
        return n_frames, n_vtot, n_wmol, gshas

    ds_dir = REPO_ROOT / "data/training_dataset"
    n_tr, n_vtot, n_wmol, sha_tr = _scan_extxyz(ds_dir / "train_529_vasp_pbe_d3bj.extxyz")
    n_va, _, _, sha_va = _scan_extxyz(ds_dir / "val_34_vasp_pbe_d3bj.extxyz")
    with (ds_dir / "same_cell_pairs_98.csv").open("r", encoding="utf-8", newline="") as fh:
        n_pairs = len(list(csv.DictReader(fh)))
    assert (n_tr, n_vtot, n_wmol, n_va, n_pairs) == (529, 367, 452, 34, 98), (
        n_tr, n_vtot, n_wmol, n_va, n_pairs
    )
    assert len(sha_tr) == 529 and len(sha_va) == 34 and len(sha_tr | sha_va) == 563

    print(
        json.dumps(
            {
                "status": "OK",
                "model_pb_sha256_verified": True,
                "d3_smooth_tail_pbc_fd": fd_sm,
                "d3_smooth_tail_nopbc_fd": fd_np,
                "d3_vasp_exact_pbc_fd": fd_ex,
                "virial_decomposition_exact_zero_intra_leakage": True,
                "training_dataset_verified": {
                    "n_train": n_tr,
                    "n_supervise_virial_tot": n_vtot,
                    "n_supervise_virial_mol": n_wmol,
                    "n_val": n_va,
                    "n_same_cell_pairs": n_pairs,
                    "n_unique_geometry_sha256": len(sha_tr | sha_va),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
