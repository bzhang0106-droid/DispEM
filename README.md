# DispEM

Code, pretrained neural-network weights, analytical PBE-D3(BJ) dispersion module, topological molecular virial decomposition utilities, and benchmark datasets for **DispEM**.

Author: **Bin Zhang**

---

## Overview

`DispEM` is a conservative machine-learning interatomic potential (MLIP) for CHNO energetic molecular crystals, liquid acetone, and concentrated CL-20/TNT/acetone solutions. It combines:

1. **Short-range deep neural network (`6.0 Å` cutoff)** fine-tuned from the two-body embedding DeepPot architecture (`DispEM_NN_final.pb`, `type_map = ["C", "H", "N", "O"]`) on a single-functional periodic reference dataset (`VASP 6.4.2 PAW_PBE + Grimme PBE-D3(BJ)`, `ENCUT = 900 eV`, `529` unique training frames and `98` same-cell energy-difference pairs).
2. **Intermolecular virial (`W_mol`) and same-cell barrier (`ΔE_pair`) joint supervision**, which separates covalent intramolecular stress from intermolecular packing pressure (`W_tot = W_intra + W_mol`) and restores uphill high-angle nitro-torsion barriers.
3. **Fixed-parameter analytical Grimme PBE-D3(BJ) dispersion** (`s6 = 1.0`, `s8 = 0.7875`, `a1 = 0.4289`, `a2 = 4.4407 bohr`) with a `C^2`-continuous quintic radial switch (`10.0–12.0 Å`, coordination number switch `8.0–10.0 Å`) and analytical isotropic continuum tail correction (zero fitted dispersion parameters).

---

## Key Benchmark Highlights

- **Strained neat crystals (80-frame uniaxial-strain benchmark):** Intermolecular pressure `P_mol` RMSE drops from `16.89` (EMFF) to **`0.21 kbar`** (`−98.8%`); atomic force RMSE `0.1146 eV/Å`.
- **25 unique CHNO energetic crystals (161 frames, `KSPACING ≤ 0.20 Å⁻¹`):** Centered energy `cE` RMSE **`0.79 meV/atom`**, atomic force RMSE **`0.2432 eV/Å`**, total hydrostatic pressure RMSE **`6.24 kbar`** (vs `21.80` EMFF and `58.95` MACE-OFF23(M)), median `P_mol` RMSE **`3.27 kbar`**.
- **Isolated acetone–CL-20 dimers (16 ORCA PBE-D3(BJ)/def2-TZVPP dimers):** Interaction energy MAE **`0.0373 eV`** (`0.86 kcal/mol`), outperforming MACE-OFF23(M) (`0.0542 eV`), EMFF (`0.0889 eV`), and ReaxFF-lg (`0.6166 eV`).
- **Symplectic NVE & 100 ps 300 K / 1 bar NPT stability:** 25 ps NVE energy drift `≤ 4.34 × 10^-3 meV/atom` with `O(Δt^2)` scaling (`0.249` vs `0.250`); finite-difference force accuracy `< 1.0 × 10^-6 eV/Å`; `10.7×–12.6×` faster per MD step than MACE-OFF23(M) on 1× RTX 4090 (`13.6–57.3 ms/step` for 170–936 atoms in `binary64`).
- **Explicit-solvent CL-20/TNT/acetone solutions:** Removes EMFF's `−2.0` to `−3.1 kbar` negative pressure and `~4.8`-molecule over-solvation of caged CL-20 across concentrations, box sizes, matched-start controls, MACE-OFF23(M) controls, and 100 ps 1-bar NPT production windows (`100.0%` non-crystalline across 354–936 atoms and 22–100 ps).

---

## Repository Structure

```text
DispEM/
├── models/
│   ├── DispEM_NN_final.pb            # Frozen binary64 DeepPot short-range model (14.28 MB)
│   └── dispem_d3bj_config.json       # Fixed Grimme PBE-D3(BJ) & reference metadata + SHA-256
├── src/dispem/
│   ├── __init__.py
│   ├── d3bj.py                       # Analytical Grimme PBE-D3(BJ) (smooth_tail & vasp_exact)
│   ├── virial.py                     # Topological molecular virial decomposition (W_tot = W_intra + W_mol)
│   └── calculator.py                 # Standalone ASE Calculator (DeepPot + analytical D3(BJ))
├── scripts/
│   └── verify_finite_difference.py   # Model SHA-256, D3(BJ) FD forces/virials, & W_mol unit tests
├── data/
│   ├── training_dataset/             # Raw VASP PBE-D3(BJ) (900 eV) train (529) & val (34) .extxyz + 98 pairs CSV
│   ├── tables/                       # All 15 publication benchmark CSV tables (Tables 1-3, S1-S12)
│   └── figure_source_values/         # Source CSV datasets for all 22 manuscript & SI figures (Figures 1-7, S1-S15)
├── CITATION.cff
├── CHECKSUMS.sha256
├── LICENSE
├── environment.yml
└── requirements.txt
```

---

## Installation & Quick Start

```bash
pip install -r requirements.txt
# Run standalone model checksum, analytical D3(BJ) finite-difference, and virial decomposition tests:
python scripts/verify_finite_difference.py
```

### Evaluating Energies, Forces, and Molecular Pressures in ASE

```python
import sys
sys.path.insert(0, "src")

from ase.io import read
from dispem import DispEMCalculator

atoms = read("your_chno_structure.cif")
atoms.calc = DispEMCalculator("models/DispEM_NN_final.pb")

energy_eV = atoms.get_potential_energy()
forces_eV_A = atoms.get_forces()
stress_eV_A3 = atoms.get_stress()
p_mol_kbar = atoms.calc.results["P_mol_kbar"]
print(f"E = {energy_eV:.4f} eV, P_mol = {p_mol_kbar:+.3f} kbar")
```

### Loading the Raw VASP PBE-D3(BJ) Training & Validation Datasets

All `529` training frames (`data/training_dataset/train_529_vasp_pbe_d3bj.extxyz`) and `34` internal validation frames (`data/training_dataset/val_34_vasp_pbe_d3bj.extxyz`) are provided in standard ASE Extended XYZ format alongside the `98` same-cell energy-difference pair index (`data/training_dataset/same_cell_pairs_98.csv`). Each frame stores raw `VASP 6.4.2 PAW_PBE + Grimme PBE-D3(BJ)` (`ENCUT = 900 eV`) total energy (`energy`, eV), atomic forces (`forces`, eV/Å), Voigt stress (`stress`, eV/Å³), total and intermolecular virial tensors (`virial_tot_eV`, `virial_mol_eV`, eV), unwrapped intramolecular displacements (`mol_dr`, Å), supervision flags (`529` E/F, `367` `W_tot`, `452` `W_mol`), and `geometry_sha256`.

```python
from ase.io import read

train_frames = read("data/training_dataset/train_529_vasp_pbe_d3bj.extxyz", index=":")
val_frames = read("data/training_dataset/val_34_vasp_pbe_d3bj.extxyz", index=":")

fr0 = train_frames[0]
print(fr0.info["frame_id"], fr0.info["regime"], fr0.get_potential_energy(), fr0.info["P_mol_kbar"])
```

---

## Model Verification

- **File:** `models/DispEM_NN_final.pb` (`14,275,560` bytes)
- **SHA-256:** `0978d020676b3d3482ea99d420f1caba2023648490fd71427c966c8b46d0dd50`
- Full file integrity checksums are recorded in [`CHECKSUMS.sha256`](CHECKSUMS.sha256).

---

## License

This repository is released under the [MIT License](LICENSE).
