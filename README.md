# PhotoIFU

`photoifu` treats PSF-matched multi-band imaging as a low-resolution photometric
integral field unit: every spatial pixel has a coarse SED. The package fits the
pixel SEDs with the same model used in the PhotoIFU paper (Zhu et al.), builds
resolved maps of the fitted properties, groups pixels with GMM/PCA in
physical-property space, and compares selected apertures with the rest of the
host.

## Install

Everything installs with [pixi](https://pixi.sh) (macOS arm64 and Linux x86-64):

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once, if you do not have pixi
git clone https://github.com/ydzhuastro/photoifu.git && cd photoifu
pixi install       # Python env, including python-fsps compiled with gfortran
pixi run setup     # download the Parrot emulator and clone the FSPS data
pixi run test
```

`pixi run setup` puts two files from Mathews et al. (2023) in `data/` (the
stitched Parrot emulator, checked against its SHA-256, and the Gallazzi et al.
2005 mass-metallicity table) and clones FSPS into `external/fsps`. The pixi
environment points `PHOTOIFU_DATA` and `SPS_HOME` there.

Without pixi: `pip install -e ".[fit]"` in a Python 3.10 environment with a
Fortran compiler, then `python -m photoifu.fitting.data` and set `SPS_HOME` to
an FSPS checkout.

## Fit pixel SEDs

Quick check with eight pixels of JADES 206183 (the Cosmic Ember) from the paper:

```bash
pixi run demo-fit   # about 4 minutes on 8 cores
```

This fits `examples/data/fit_demo_206183.csv` with the paper settings and
compares the results with the paper fits (`examples/check_fit_demo.py`). Stellar
mass agrees to within 0.04 dex, and most paper values fall inside the new 68%
intervals. The brightest pixel (S/N about 900) can miss, because 200 live points
underestimate its posterior widths; use `--n-live 1000 --n-eff 5000` for such pixels.

For your own catalog:

```bash
pixi run photoifu-fit my_catalog.csv --outdir fits/my_galaxy --nproc 8
```

The catalog needs `ID`, a redshift column (`Z`, `z` or `z_phot`), and fluxes
with errors in nJy (`F444W`, `F444W_e`, ...; see `FILTER_MAP` in
`photoifu/fitting/run.py` for the supported HST and JWST bands). Bands with a
non-positive error are ignored for that row.

The model is the Parrot/Prospector-beta model of Mathews et al. (2023): a
seven-bin non-parametric SFH with a continuity prior, the Gallazzi et al.
(2005) stellar mass-metallicity prior, a two-component dust attenuation model,
nebular line and continuum emission with free gas-phase metallicity and fixed
ionization parameter, dust and AGN-torus emission. Photometry comes from the
neural-network emulator; posteriors are sampled with Nautilus.

The defaults reproduce the fits in the paper. Options:

| Option | Default (paper) | Meaning |
|---|---|---|
| `--sed-flux-scale` | 1000 | Fluxes are multiplied by this before fitting; masses and SFRs are scaled back |
| `--zred-sigma` | 0.02 | Width of the redshift prior (truncated at +-0.1); `0` fixes z |
| `--n-live`, `--n-eff` | 200, 2000 | Nautilus live points and effective sample size. Use 1000/5000 for bright pixels or binned elements |
| `--mask-bands` | none | Leave bands out, e.g. `F210M,F200W` |
| `--fix` | none | Fix free parameters, e.g. `log_fagn=-5` |
| `--error-floor` | 0 | Fractional flux error added in quadrature |
| `--seed` | 42 | Base seed; each object gets its own stream from (seed, ID) |
| `--timeout-min` | 150 | Kill and skip an object that runs longer than this |

The emulator's own test-set scatter is always added to the photometric errors
in quadrature, as in the paper.

Outputs in `--outdir`, for object `<ID>`:

| File | Content |
|---|---|
| `em-<ID>.h5` | Prospector results file (chain in scaled-fit units) |
| `em-<ID>-params.csv` | weighted 16/50/84th percentiles of all parameters; SFR in each SFH bin (`SFR_bin_<k>`, upper edge `SFR_bin_<k>_t` in Myr); `logmass` (surviving stellar mass), `log_ssfr` (0-30 Myr), `log_sfr_ratio0`; `chi2_map`, `ess`, `n_like`, `sampling_time_s` |
| `em-<ID>-draws.npz` | 500 equal-weight joint posterior draws of the parameters and derived quantities |
| `all_params.csv`, `status.csv`, `run_config.json` | all rows, run status per object, run settings |

Fits restart where they stopped: objects with an existing `params.csv` are skipped.

### Speed

One model evaluation (13 NIRCam bands) takes 0.1 ms with the emulator and
16 ms with direct FSPS on one Apple M4 Max core. A full pixel fit with the paper
settings takes a median of 2-3 core-minutes, most of it spent by Nautilus on
training its proposal networks rather than on the model.

## Analyze resolved SED outputs

```bash
pixi run demo      # examples/run_analysis_only.py with the included 206183 tables
```

The included tables are the paper products for JADES 206183 (the Cosmic Ember):
the 7340 fitted pixels with their photometry (`cut_image_206183.csv`, which is
also a valid `photoifu-fit` input), their fitted properties from the paper
(`all_params_206183.csv`), and the regions A, B, C1 and C2 of the paper
(`regions_206183.yaml`). The demo writes maps, the GMM/PCA clustering and region
comparisons to `examples/outputs/`. Neighboring pixels are correlated after PSF
matching, so the pixel-level p-values in the region summary are descriptive. The
clustering uses only fitted physical properties
(`logmass`, `log_ssfr`, `dust2`, `gas_logz`, `logSFRratio0`); pixel positions
are used only to map the results back onto the image.

Regions are given as YAML boxes or circles:

```yaml
regions:
  A:
    shape: box
    xmin: 31
    xmax: 44
    ymin: 31
    ymax: 43
    class: A
```

## Public API

```python
from photoifu.io import load_pixel_table, load_sed_table
from photoifu.cube import infer_grid, load_pixel_photometry, table_to_map
from photoifu.analysis import build_property_maps, run_gmm_pca, compare_regions
from photoifu.plotting import plot_sed_maps, plot_gmm_pca, plot_region_comparisons
from photoifu.regions import load_regions, assign_region_labels
from photoifu.fitting.run import main as fit       # same as the photoifu-fit command
```

`photoifu.sed` is a small, dependency-light FSPS example kept for teaching; use
`photoifu.fitting` for real fits.

## Citation

Please cite Zhu et al. (PhotoIFU paper) and the software release on Zenodo,
[doi:10.5281/zenodo.24617814](https://doi.org/10.5281/zenodo.24617814), and Mathews et al. (2023) for
the Parrot emulator, Johnson et al. (2021) for Prospector, Lange (2023) for
Nautilus and Conroy et al. (2009, 2010) for FSPS.

## Development note

This package was developed with the assistance of Codex (GPT-5.6 Sol) and
Claude Code (Claude Opus 5.5). The workflow and outputs have been reviewed and
verified by the author.

## License

MIT. See `LICENSE`.

The emulator model, priors and FSPS source in `photoifu/fitting/` (`emulator.py`,
`priors.py`, `sps.py`, `fsps_model.py`) are adapted from the code of Mathews et
al. (2023), https://github.com/elijahmathews/MathewsEtAl2023, Copyright (c) 2023
Elijah Mathews, MIT License (see `LICENSE`). The Parrot
emulator file is not included in this repository; `pixi run setup` downloads it
from that repository.
