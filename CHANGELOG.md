# Changelog

## v1.0.1 (2026-11-28)

- Package version in `pyproject.toml` and `CITATION.cff` matches the release.

## v1.0 (2026-11-28)

- Production SED fitter of the PhotoIFU paper (`photoifu-fit`): Parrot emulator,
  Prospector model and Nautilus sampling, installed with pixi.
- `pixi run demo-fit`: fits eight pixels of JADES 206183 and compares them with
  the paper fits.
- Example data for JADES 206183 from the paper: pixel photometry, fitted
  properties and regions, used by `pixi run demo`.
- License notice for the code adapted from Mathews et al. (2023).
