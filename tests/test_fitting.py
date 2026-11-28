"""Tests for photoifu.fitting (skipped when the fitting dependencies are missing)."""

import numpy as np
import pytest

pytest.importorskip("prospect")
pytest.importorskip("jax")

from photoifu.fitting import fsps_model, posterior  # noqa: E402
from photoifu.fitting.data import EMULATOR_FILE, data_path  # noqa: E402
from photoifu.fitting.priors import FastTruncatedNormal, FastUniform  # noqa: E402


def test_sfr_bins_match_model_mass_distribution():
    rng = np.random.default_rng(1)
    logm = np.array([10.3])
    ratios = rng.normal(0, 0.3, size=(1, 6))
    for z in (1.3171, 2.2251, 3.69):
        sfr, _ = posterior.sfr_bins(logm, ratios, z)
        masses = fsps_model.logmass_to_masses(massmet=[logm[0], 0.0], logsfr_ratios=ratios[0], zred=[z])
        agebins = fsps_model.zred_to_agebins(zred=[z])
        dt = 10 ** agebins[:, 1] - 10 ** agebins[:, 0]
        np.testing.assert_allclose(sfr[0], masses / dt, rtol=1e-10)


def test_sfr_bin_edges():
    _, edges = posterior.sfr_bins(np.array([10.0]), np.zeros((1, 6)), 2.2251)
    np.testing.assert_allclose(edges[:2], [30.0, 100.0], rtol=1e-3)


def test_prior_bounds():
    assert FastUniform(a=0, b=1)(2.0) == -np.inf
    assert FastTruncatedNormal(a=0, b=1, mu=0.5, sig=1)(2.0) == -np.inf
    assert np.isfinite(FastTruncatedNormal(a=0, b=1, mu=0.5, sig=1)(0.3))


def test_weighted_quantiles():
    x = np.array([0.0, 1.0, 2.0])
    w = np.array([0.0, 1.0, 0.0])
    assert posterior.weighted_quantiles(x, w, q=[0.5])[0] == pytest.approx(1.0)


@pytest.mark.skipif(not data_path(EMULATOR_FILE).exists(), reason="run `pixi run get-data` first")
def test_emulator_model_options():
    from sedpy.observate import load_filters
    from photoifu.fitting.emulator import build_model_emulator

    obs = {"filters": load_filters(["jwst_f150w", "jwst_f444w"]), "zred": 2.2251}
    free_z = build_model_emulator(obs=obs, emulfp=str(data_path(EMULATOR_FILE)))
    fixed = build_model_emulator(obs=obs, emulfp=str(data_path(EMULATOR_FILE)),
                                 zred_sigma=0, fixed={"log_fagn": -5})
    assert "zred" in free_z.theta_labels()
    assert "zred" not in fixed.theta_labels() and "log_fagn" not in fixed.theta_labels()
    assert fixed.ndim == free_z.ndim - 2
    theta = fixed.prior_transform(np.full(fixed.ndim, 0.5))
    phot = np.asarray(fixed.predict_phot(theta))
    assert phot.shape == (2,) and np.all(phot > 0)
