# Effective lead time and decomposition leakage in data-driven forecasts of solar activity indices

[![tests](https://github.com/tardellirs/solar-forecast-leakage/actions/workflows/tests.yml/badge.svg)](https://github.com/tardellirs/solar-forecast-leakage/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](requirements.txt)
[![Protocol: SHA-256](https://img.shields.io/badge/protocol-SHA--256%20%2B%20deviation%20log-informational.svg)](docs/protocolo.md)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24974394.svg)](https://doi.org/10.5281/zenodo.24974394)
[![Protocol DOI](https://img.shields.io/badge/protocol%20DOI-10.5281%2Fzenodo.24974241-blue.svg)](https://doi.org/10.5281/zenodo.24974241)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13495-b31b1b.svg)](https://arxiv.org/abs/2612.13495)
[![Hugging Face dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-solar--forecast--leakage-yellow.svg)](https://huggingface.co/datasets/tardellirs/solar-forecast-leakage)

Code, protocol, deviation log and results for the paper

> **Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity Indices**, T. R. C. Stekel, preprint [arXiv:2612.13495](https://arxiv.org/abs/2612.13495) (2026).

The study asks how two common pre-processing steps change what a forecast of the sunspot number or of the F10.7 radio
flux actually measures:

1. **Centred smoothing.** The 13-month smoothed sunspot number at month *s* needs raw data up to *s* + 6; the 81-day
   centred F10.7 mean at day *s* needs data up to *s* + 40. A forecast scored against, or fed with, these series works
   at an *effective* lead that is shorter than its nominal horizon. We measure the error against effective lead.
2. **Signal decomposition.** Variational mode decomposition (VMD) computed over a span that includes the forecast
   period leaks future information. We measure it on solar indices for five decomposition regimes, three ways of
   using the modes, and synthetic controls whose honest error is known in advance.
3. **What the record can resolve.** With about thirteen independent test cycles, we report intervals and the minimum
   detectable effect, and compare with operational references (McNish–Lincoln in its NOAA form, and a
   re-implementation of the NOAA/SWPC experimental cycle-progression curve).

## Findings at a glance

- **Smoothing is bookkeeping, not skill.** On the 13-month smoothed sunspot number a nominal horizon *h* is an
  effective lead of *h* − 6 months. The same linear model looks almost perfect one step ahead and is ten times worse
  one month after the last observation.
- **Decomposing the whole series leaks the future.** A VMD that sees the test period cuts the one-month error to about
  a tenth, and does the same on surrogate series with no solar physics in them. Decomposed causally, VMD changes the
  error by a few per cent at most. A wavelet transform (MODWT) and CEEMDAN give the same picture, with apparent
  gains of very different sizes.
- **McNish–Lincoln is not beaten at equal information.** With equal information dates, no data-driven model beats a
  re-implemented McNish–Lincoln forecast once that forecast uses the months of the target window already observed
  (D26). Intervals and minimum detectable effects are reported for every comparison.

<p align="center">
  <img src="figures/v2/fig03_lead.png" width="49%" alt="Error against effective lead for smoothed and raw inputs">
  <img src="figures/v2/fig05_leak.png" width="49%" alt="Error ratio of decomposition regimes against no decomposition">
</p>

## Repository layout

```
docs/        protocol (protocolo.md, SHA-256 in protocolo.sha256) and the log of deviations D1–D23 (Portuguese)
scripts/     every analysis, one script per step (see "Pipeline")
results/     text and CSV outputs that every number in the paper is taken from
figures/     v2/: the paper's figures (PDF and PNG) by scripts/figures_v2.py
data/        input data are not redistributed: scripts/get_data.py downloads and verifies them
             (forecasts and series as used are on the Hugging Face Hub, see "Data")
tests/       fast checks of the core components (VMD port, causality of the references, smoothing)
```

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # numpy, scipy (analyses)
python scripts/get_data.py                 # downloads SILSO and CelesTrak files, verifies the analysed window
make test                                  # a few seconds
make lead                                  # effective-lead curves and operational references (minutes)
make figures                               # needs requirements-figures.txt, a LaTeX install with lmodern, and pdftoppm
```

Run every script from the repository root with `python3 -I`. BLAS threads are pinned to one inside the parallel
scripts.

## Data

| File | Content | Provider |
|---|---|---|
| `SN_m_tot_V2.0.txt` | monthly mean total sunspot number, version 2.0 | WDC-SILSO, Royal Observatory of Belgium, Brussels |
| `SN_ms_tot_V2.0.txt` | 13-month smoothed monthly sunspot number, version 2.0 | WDC-SILSO |
| `SN_d_tot_V2.0.txt`, `SN_y_tot_V2.0.txt` | daily and yearly sunspot number (pilot only) | WDC-SILSO |
| `SW-All.csv` | daily observed 10.7 cm solar radio flux (`F10.7_OBS`), from October 1957 | CelesTrak; flux measured by DRAO/NRC Canada |

**Reserve.** Everything from January 2023 onwards is a reserve: it is cut when the files are loaded, and only
`scripts/reserve_eval.py` reads it. Because providers revise their files, `get_data.py` checks a SHA-256 of the
analysed window only (rows before 2023), against the files retrieved on 2026-12-07; a copy downloaded later will not
reproduce the reserve results exactly, since its last months are provisional and get revised.

Data are © their providers and are used under their terms; please cite them as indicated in the paper.

**Forecasts on Hugging Face.** Every test-period forecast behind the paper (about 8.5 million rows, each with its
information date and effective lead), the per-cycle scores, the synthetic controls and the input series as used are
on the Hugging Face Hub as [`tardellirs/solar-forecast-leakage`](https://huggingface.co/datasets/tardellirs/solar-forecast-leakage)
(Parquet, CC BY-NC 4.0 because of the SILSO terms). A new forecast can be scored there against the published models
at equal information dates without rerunning this pipeline:

```python
from datasets import load_dataset
ds = load_dataset("tardellirs/solar-forecast-leakage", "lead_time_forecasts")
```

## Pipeline

| Step | Make target | Script(s) | Main outputs | Cost |
|---|---|---|---|---|
| Effective lead, SSN | `lead` | `lead_curve.py` | `lead_curve.{txt,csv}` | minutes |
| Effective lead, networks | `nets-lead` | `lead_nets.py` | `lead_nets.{csv,npz,log}` | ~1 h on 180 vCPU |
| Operational references | `lead` | `lead_refs.py`, `swpc_ref.py`, `swpc_intervals.py` | `lead_refs.*`, `swpc_ref.*`, `swpc_intervals.txt` | ~1 min |
| Effective lead, F10.7 | `lead` | `lead_curve_f107.py` | `lead_curve_f107.*` | seconds |
| Decomposition, linear models | `decomp` | `decomp_matrix.py`, `decomp_summary.py`, `inference.py` | `decomp_*`, `decomp_inference.*` | ~30 min on 180 vCPU |
| Decomposition, networks | `nets-decomp` | `decomp_nets.py` (resumable), `inference.py` | `decomp_nets*` | ~550 CPU-hours |
| Mechanism and checks | `checks` | `filter_weights.py`, `jeon_metrics.py`, `separate_block_*.py` | `filter_weights.*`, `jeon_metrics.txt`, `separate_block_check.txt` | minutes |
| Sensitivity analyses (D20, D22, D23) | `sensitivity` | same scripts with `SOLAR_SENS=ssn1849` or `f107adj`; `SOLAR_K=8` for eight VMD modes; `SOLAR_METHOD=modwt` or `ceemdan` (`decomp_alt.py`, `requirements-alt.txt`) | `*_ssn1849*`, `*_f107adj*`, `lead_curve_f107_adj.*`, `decomp_k8_*`, `decomp_modwt_*`, `decomp_ceemdan_*` | ~2 h on 7 cores |
| Figures | `figures` | `fig_modes_data.py`, `figures_v2.py` (style in `figstyle.py`) | `results/fig_modes.npz`, `figures/v2/` | ~2 min |

The network steps ran on a 180-vCPU cloud machine (Python 3.12.3, numpy 2.5.5, scipy 1.18.1, torch 2.15.0+cpu);
everything else on a laptop (Python 3.14, numpy 2.4, scipy 1.17).

Large intermediate outputs are not in this repository: the per-task records of the linear decomposition matrix
(`decomp_records.csv.gz`, 17 MB) and the saved test predictions (`decomp_pred/`, `decomp_nets_pred/`,
`decomp_k8_pred/`). They are regenerated by the steps above.

## The reserve, evaluated once

The reserve (January 2023 to the end of the 2026-12-07 copy: the rise and maximum of Cycle 25) was evaluated once,
on **8 December 2026**, following the plan of deviation D24, which was pushed to this repository before the reserve
was read (commit f6c75b3). A dry run with Cycle 24 in place of the reserve reproduced the published Cycle-24 results
first (`results/reserve_dryrun/check.txt`, commit b42c6b7). The final run (`results/reserve/`, started
2026-12-08T10:03:39 as recorded in `results/reserve/LOCK`) refuses to run a second time.

Both main results reappear. A forecast on smoothed inputs reported as 12 months ahead has about the error of a
raw-input forecast 6 months ahead, and a global VMD lowers the one-month error to about 0.11 of that without
decomposition, while causal VMD stays within a few per cent of 1. See `results/reserve/reserve_eval.txt`.

```bash
python3 -I scripts/reserve_eval.py --dry-run      # Cycle 24 as the reserve, about 1 min
python3 -I scripts/reserve_dryrun_check.py        # compare with the published Cycle-24 results
```

## Protocol and deviations

The analysis plan was written and hashed before the final runs: `docs/protocolo.md` (verify with
`cd docs && shasum -a 256 -c protocolo.sha256`) and deposited with its deviation log on Zenodo on 8 December 2026,
before the reserve was evaluated: [doi:10.5281/zenodo.24974241](https://doi.org/10.5281/zenodo.24974241). It is not a preregistration. Every later change, including the
thirteen decided after test results had been seen, is logged with its reason in `docs/desvios.md` (D1–D26). Both
documents are in Portuguese; the paper's Methods section gives them in English. Scripts named `pilot_*`, `deep_leak.py`, `vmd_leak.py`,
`vmd_noise_control.py`, `ar_lag_check.py` and `bootstrap.py` belong to the pilot study that preceded the protocol;
as declared in the protocol (Section 2), the pilot touched the 2023+ segment once.

## Implementation notes

- **Other decompositions.** `scripts/decomp_alt.py`: MODWT multiresolution analysis (LA(8), three levels; checked
  against PyWavelets) and CEEMDAN (PyEMD, fixed seed), four additive components each, like VMD with K = 4.
- **VMD.** `scripts/vmd_core.py` is a memory-light port of vmdpy 0.2 (Carvalho et al. 2020, MIT License), after
  Dragomiretskiy and Zosso (2014). It has the same arithmetic, drops the *oldest* sample of an odd-length input (vmdpy
  drops the newest, which in a causal window is the forecast origin) and sorts modes by centre frequency.
- **Causality.** Every reference forecast and every causal decomposition uses only data available at the forecast
  origin; `tests/test_causality.py` perturbs all later values and checks that no forecast changes.
- **Inference.** Diebold–Mariano with the Harvey–Leybourne–Newbold correction and fixed-*b* critical values
  (Kiefer and Vogelsang 2005), circular block bootstrap, per-cycle Wilcoxon tests and leave-one-cycle-out ranges.

## Citation

If you use this code, please cite the paper and this repository (`CITATION.cff`):

> Stekel, T. R. C. (2026). Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity
> Indices. arXiv:2612.13495. https://doi.org/10.48550/arXiv.2612.13495

The journal reference will be added on publication.

## License

Code: MIT License (`LICENSE`). Third-party components and data: see `THIRD_PARTY_NOTICES.md`.
