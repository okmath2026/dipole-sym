# dipole-sym

Supplementary verification script and numerical datasets for:

> **Twist-Induced Finite-Size Spectra and Signatures of Short-Distance Mixing in Angular-Dipole-Deformed Planar $\mathcal{N}=4$ Super Yang–Mills**  
> Yong Zhang and Qingyu Zhang  
> *Brazilian Journal of Physics* **57**, 7 (2027), pp. 1–11  
> DOI: [10.1007/s13538-026-02177-6](https://doi.org/10.1007/s13538-026-02177-6)

## Authors

- **Yong Zhang** (Y.Z.)  
  School of Mathematics and Statistics, Yancheng Teachers University, Yancheng 224002, P. R. China  
  ORCID: [0000-0002-5917-3753](https://orcid.org/0000-0002-5917-3753) | Email: `zyyctc@126.com`
- **Qingyu Zhang** (Q.Z., corresponding author)  
  School of Physics and Electronic Engineering, and School of Teacher Education, Jiangsu University, Zhenjiang 212013, Jiangsu, China  
  ORCID: [0009-0002-4939-0233](https://orcid.org/0009-0002-4939-0233) | Email: `zhangqingyu2026@126.com`

## Repository Contents

The standalone verification script (`lhfj-cw9d-short-spectrum.py`) and all seven numerical CSV datasets below are byte-for-byte identical to the supplementary package submitted with the manuscript. (The published article contains analytical formulas and Table 1, and no figures; only the README metadata has been updated for public release.)

| File | Manuscript Section(s) | Rows | Description |
| :--- | :--- | :---: | :--- |
| `lhfj-cw9d-short-spectrum.py` | Secs. 3.1–3.3, 4.2–4.9 | — | Standalone Python 3 / NumPy verification script (no external packages beyond NumPy) |
| `short-spectrum-results.csv` | Sec. 3.1, Table 1, Sec. 3.3 | 84 | All 84 cyclic eigenvalues across $L\in\{2,3,4\}$, $M\in\{1,2,3\}$, $\theta\in\{0,\pi/6,\pi/3,\pi/2\}$ ($M=1$: 12; $M=2$: 28 matching Table 1; $M=3$: 44) |
| `half-twist-scan.csv` | Sec. 4.2 | 119 | All 119 $M=2$, $\theta=\pi/2$ eigenvalues for $L=2\text{--}20$, confirming $H^{(M=2)}_{\pi/2}=4\mathbf{1}_{\mathrm{cyclic}}$ |
| `contact-coupling-results.csv` | Sec. 4.6 | 1,350 | Contact-perturbed spectra and bound-state emergence checks up to $L=30$ |
| `threshold-scaling-results.csv` | Sec. 4.7 | 90 | Attractive-threshold Robin finite-size scaling checks up to $L=320, 321$ |
| `double-scaling-results.csv` | Sec. 4.8 | 98 | Near-half-twist double-scaling contact crossover checks up to $L=30$ (column `lambda` denotes $\kappa$) |
| `contact-flow-results.csv` | Sec. 4.9 | 252 | Hellmann–Feynman spectral-flow slope and unit sum-rule residuals up to $L=30$ |
| `contact-resolvent-results.csv` | Sec. 4.9 | 114 | Finite-chain local resolvent convergence and spectral-weight conservation ($W_{\mathrm{cont}}+W_b=1$) checks up to $L=400$ |
| `supplementary-README.txt` | Metadata | — | Plain-text companion notes and updated publication metadata |

## Requirements and Reproduction

- **Tested environment:** Python 3.12.10, NumPy 2.4.3 (any standard Python 3.10+ with NumPy is supported).

### Reproduce the 84 Main Eigenvalues (Section 3.1 & Table 1)

```bash
python lhfj-cw9d-short-spectrum.py --output short-spectrum-results.csv
```

### Reproduce the Half-Twist Scan (Section 4.2, 119 Eigenvalues)

```bash
python lhfj-cw9d-short-spectrum.py --lengths 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --derivatives 2 --thetas 1.5707963267948966 --output half-twist-scan.csv
```

### Additional Verification Modes

The script provides built-in flags for all extended checks reported in Sections 4.2–4.9:

- `--check-tangent-slopes` (half-twist tangent slopes and curvatures)
- `--check-contact-coupling --contact-output <path>` (contact-modified quantization and rank-one splitting)
- `--check-double-scaling --scaling-output <path>` (near-half-twist double-scaling crossover)
- `--check-contact-flow --flow-output <path>` (Hellmann–Feynman spectral flow and unit sum rule)
- `--check-threshold-scaling --threshold-output <path>` (attractive-threshold Robin finite-size scaling)
- `--check-contact-resolvent --resolvent-output <path>` (local resolvent and spectral-weight conservation)

Run `python lhfj-cw9d-short-spectrum.py --help` to view all command-line parameters and defaults.

## Funding

- National Natural Science Foundation of China (Grant No. 11871417)
- 2026 Jiangsu Provincial Teacher Development Research Project (Grant No. 2026jsfz-b004)

## License

This repository is released under the [MIT License](LICENSE).
