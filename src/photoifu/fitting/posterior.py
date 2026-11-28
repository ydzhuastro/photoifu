"""Posterior summaries for one fitted object.

All summaries use the nested-sampling weights. SFRs in the non-parametric SFH
bins are computed per posterior sample with the model's own age bins
(``fsps_model.zred_to_agebins``, WMAP9), so derived ratios such as sSFR come
from the joint posterior.
"""

import numpy as np

from .fsps_model import zred_to_agebins


def weighted_quantiles(x, w, q=(0.16, 0.5, 0.84)):
    """Quantiles of a weighted sample (midpoint CDF, so point masses are respected)."""
    order = np.argsort(x)
    ws = w[order]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return np.interp(q, cw, x[order])


def equal_weight_draws(chain, weights, n, rng):
    p = weights / weights.sum()
    return chain[rng.choice(len(p), size=n, p=p)]


def sfr_bins(logmass_formed, logsfr_ratios, zred):
    """SFR (Msun/yr) in each SFH bin, for arrays of samples.

    ``logsfr_ratios[:, i]`` is log10(SFR_i / SFR_{i+1}), youngest bin first, and
    ``logmass_formed`` is the total mass formed, as in the Prospector
    continuity SFH used by the model.
    """
    agebins = zred_to_agebins(zred=np.atleast_1d(zred))
    dt = 10.0 ** agebins[:, 1] - 10.0 ** agebins[:, 0]
    ratios = 10.0 ** np.clip(logsfr_ratios, -10, 10)
    rel = np.ones((len(logmass_formed), agebins.shape[0]))
    for i in range(1, agebins.shape[0]):
        rel[:, i] = rel[:, i - 1] / ratios[:, i - 1]
    sfr0 = 10.0 ** logmass_formed / (rel * dt).sum(axis=1)
    return rel * sfr0[:, None], 10.0 ** agebins[:, 1] / 1e6


def summarize(chain, weights, labels, zred, flux_scale=1.0, mfrac=np.nan,
              n_draws=500, rng=None):
    """Return (row, draws): weighted quantiles and equal-weight joint draws.

    Masses and SFRs are converted back to physical units with ``flux_scale``.
    ``logmass`` is the surviving stellar mass when ``mfrac`` is given.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    labels = list(labels)
    w = np.asarray(weights, float)
    w = w / w.sum()
    row = {"ess": 1.0 / np.sum(w ** 2), "n_samples": len(w)}
    for i, lab in enumerate(labels):
        row[lab + "_e"], row[lab], row[lab + "_E"] = weighted_quantiles(chain[:, i], w)

    i_mass = labels.index("massmet_1")
    i_sfh = [i for i, lab in enumerate(labels) if lab.startswith("logsfr_ratios")]
    log_scale = np.log10(flux_scale)
    sfr, t_edge = sfr_bins(chain[:, i_mass] - log_scale, chain[:, i_sfh], zred)
    logmass = chain[:, i_mass] - log_scale + (np.log10(mfrac) if np.isfinite(mfrac) else 0.0)
    derived = {"logmass": logmass,
               "log_ssfr": np.log10(np.clip(sfr[:, 0], 1e-30, None)) - logmass,
               "log_sfr_ratio0": np.log10(np.clip(sfr[:, 0], 1e-30, None) / np.clip(sfr[:, 1], 1e-30, None))}
    for k in range(sfr.shape[1]):
        derived[f"SFR_bin_{k}"] = sfr[:, k]
        row[f"SFR_bin_{k}_t"] = t_edge[k]
    for name, values in derived.items():
        row[name + "_e"], row[name], row[name + "_E"] = weighted_quantiles(values, w)
    row["mfrac"] = mfrac
    row["logmass_is_surviving"] = bool(np.isfinite(mfrac))

    idx = rng.choice(len(w), size=n_draws, p=w)
    draws = {"labels": np.array(labels), "theta": chain[idx]}
    for name, values in derived.items():
        draws[name] = values[idx]
    return row, draws
