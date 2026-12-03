# No Prize for Per-Atom Angular Bandwidth: Bounding Adaptive $l_{\max}$ in Equivariant Neural Force Fields

Official reproduction code and cached per-atom force-error arrays for the paper:

> **No Prize for Per-Atom Angular Bandwidth: Bounding Adaptive $l_{\max}$ in Equivariant Neural Force Fields**  
> Hyunmog Kim  
> *Accepted into the 2nd SIMBIOCHEM Workshop at NeurIPS 2026*

---

## Overview

$SE(3)$-equivariant message-passing interatomic potentials truncate spherical-harmonic node features at a global maximum degree $l_{\max}$. On rMD17 aspirin with MACE (`mace-torch 0.3.16`, `ScaleShiftMACE`), we test whether dynamic per-atom $l_{\max}$ allocation can beat a single global cutoff:

1. **Angular resolution vs. channel width (Table 1):** Across paired seeds $\{2, 3\}$, $L=2$ (128 channels, `984,720` trainable parameters) achieves **24.9% lower** test force RMSE (`14.50` vs. `19.30` meV/Å) than a wider $L=0$ model (192 channels, `1,147,152` parameters, `+16.5%` more parameters).
2. **Multi-seed variance (Table 2):** At 128 channels across seeds $\{1, 2, 3\}$, seed-to-seed standard deviation (`~0.65` meV/Å) rivals fine-grained gaps among $L \in \{1, 2, 3\}$, causing single-seed ablations to overstate 3-seed mean gaps by `1.5x`–`2.8x`.
3. **Cross-seed transfer bound (Table 3):** Across all three seed pairs, per-atom-frame $l_{\max}$ preferences agree slightly above marginal chance (`+1.17` to `+1.67` percentage points), yet transferring choices across all six ordered seed pairs yields **no statistically significant or consistent accuracy gain** over fixed $L=2$ (mean `-2.03%`, range `-5.39%` to `+1.30%`), and static atom-index routing degrades RMSE in all six directions (`-0.06%` to `-6.28%`). Same-seed clairvoyant selection spuriously gains `27.3%`–`30.4%` by fitting single-seed residuals.
4. **Gauge degeneracy in continuous gate penalties (Table 4):** Penalizing $B = \sum_l (2l+1)\,\overline{g_l}$ on multiplicative gates attenuates $\overline{g_1}$ and $\overline{g_2}$ equally (`|g_1 - g_2| <= 0.01`) along the $(g, W) \mapsto (\alpha g, W/\alpha)$ symmetry rather than selectively pruning high-$l$ channels.

---

## Quick Reproduction (Requires Only NumPy)

All cached per-frame, per-atom squared force error arrays (`data/oracle_cache/e_s{1,2,3}_L{1,2,3}.npy`, shape `[1000 frames, 21 atoms]`) are included in this repository (`< 1.5 MB` total). No GPU, MACE installation, or raw trajectory download is needed to reproduce Tables 1, 2, and 3:

```bash
pip install "numpy>=1.26,<3.0"

# Reproduce all 6-direction cross-seed transfer results, 95% bootstrap CIs, and agreement stats (Table 3 & Sec. 5)
python reproduce_tables.py

# Reproduce width-vs-L comparisons and 3-seed paired gap intervals (Tables 1 & 2)
python scripts/seed_statistics.py
```

---

## Repository Structure

```text
.
├── reproduce_tables.py              # Single source of truth for Table 3 & Sec. 5 (NumPy only)
├── data/
│   └── oracle_cache/                # Cached squared force errors e_s{1,2,3}_L{1,2,3}.npy
├── witten_lift/                     # From-scratch spherical harmonics, Wigner-D, and equivariant gate
│   ├── harmonics.py
│   └── adaptive_bandwidth.py
├── tests/                           # Numerical equivariance & invariance verification (~1e-14)
│   ├── test_equivariance.py
│   └── test_adaptive_bandwidth.py
└── scripts/
    ├── seed_statistics.py           # Reproduces Tables 1 & 2
    ├── generate_seed1_cache.py      # Evaluates saved MACE checkpoints on aspirin_test.xyz (CPU/GPU)
    ├── inspect_checkpoints.py       # Sums exact trainable parameters directly from .model archives
    ├── check_splits.py              # Audits frame overlap & MD17 index distances across 1k/10k splits
    ├── wl_adaptive.py               # AdaptiveIrrepsGate attachment for MACE product blocks
    └── adaptive_C_finetune.py       # Learned gate penalty sweep (Table 4)
```

---

## Running Equivariance Tests & Full MACE Evaluation (Optional)

To run the spherical-harmonic / gate equivariance unit tests or evaluate raw MACE checkpoints:

```bash
pip install torch e3nn==0.4.4 ase mace-torch==0.3.16 scipy sympy
PYTHONPATH=. python tests/test_equivariance.py
PYTHONPATH=. python tests/test_adaptive_bandwidth.py
```

---

## License

Original code and scripts in this repository are released under the [MIT License](LICENSE). External packages (`mace-torch`, `e3nn`) and the revised MD17 (`rMD17`) dataset remain governed by their respective licenses and citation terms.
