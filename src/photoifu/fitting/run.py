"""Fit pixel (or any) photometry with the PhotoIFU production model.

    pixi run photoifu-fit cut_image_209962.csv --outdir fits/209962 --nproc 48

The catalog needs an ``ID`` column, a redshift column (``Z``, ``z`` or
``z_phot``), and fluxes with errors in nJy, e.g. ``F444W`` and ``F444W_e``.
Bands with a non-finite or non-positive error are ignored for that row.

The default settings reproduce the fits of the PhotoIFU paper: Parrot emulator,
fluxes scaled by 1000 before fitting, redshift prior N(z, 0.02) truncated at
+-0.1, Nautilus with 200 live points and 2000 effective samples, and no extra
error floor. Products for object <ID> in ``--outdir``:

    em-<ID>.h5          Prospector results file (chain in scaled-fit units)
    em-<ID>-params.csv  weighted 16/50/84th percentiles, SFR bins, sSFR,
                        sampler diagnostics, chi^2 at the best fit
    em-<ID>-draws.npz   equal-weight posterior draws (theta and derived)
    all_params.csv      all params rows; status.csv: per-object run status
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd

# Catalog column -> sedpy filter name, in the order used by the paper code.
FILTER_MAP = {
    "F275W": "wfc3_uvis_f275w", "F336W": "wfc3_uvis_f336w", "F435W": "acs_wfc_f435w",
    "F606W": "acs_wfc_f606w", "F070W": "jwst_f070w", "F775W": "acs_wfc_f775w",
    "F814W": "acs_wfc_f814w", "F850LP": "acs_wfc_f850lp", "F090W": "jwst_f090w",
    "F105W": "wfc3_ir_f105w", "F160W": "wfc3_ir_f160w", "F115W": "jwst_f115w",
    "F125W": "wfc3_ir_f125w", "F140W": "wfc3_ir_f140w", "F140M": "jwst_f140m",
    "F360M": "jwst_f360m", "F150W": "jwst_f150w", "F162M": "jwst_f162m",
    "F182M": "jwst_f182m", "F200W": "jwst_f200w", "F210M": "jwst_f210m",
    "F277W": "jwst_f277w", "F460M": "jwst_f460m", "F444W": "jwst_f444w",
    "F480M": "jwst_f480m", "F300M": "jwst_f300m", "F250M": "jwst_f250m",
    "F356W": "jwst_f356w", "F335M": "jwst_f335m", "F410M": "jwst_f410m",
    "F430M": "jwst_f430m", "F770W": "jwst_f770w", "F1000W": "jwst_f1000w",
}

_CACHE = {}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("catalog")
    p.add_argument("--outdir", default=None, help="default: output_<catalog name>/ next to the catalog")
    p.add_argument("--ids-file", default=None, help="fit only the IDs listed in this file")
    p.add_argument("--nproc", type=int, default=os.cpu_count())
    p.add_argument("--sed-flux-scale", type=float, default=1000.0)
    p.add_argument("--zred-sigma", type=float, default=0.02, help="0 fixes the redshift")
    p.add_argument("--n-live", type=int, default=200)
    p.add_argument("--n-eff", type=float, default=2000)
    p.add_argument("--bright-snr", type=float, default=None,
                   help="use --n-live-bright/--n-eff-bright for objects whose total S/N "
                        "(quadrature sum over the fitted bands) is at least this value")
    p.add_argument("--n-live-bright", type=int, default=1000)
    p.add_argument("--n-eff-bright", type=float, default=5000)
    p.add_argument("--f-live", type=float, default=0.05)
    p.add_argument("--mask-bands", default="", help="comma-separated bands to leave out, e.g. F210M,F200W")
    p.add_argument("--fix", default="", help="comma-separated name=value, e.g. log_fagn=-5")
    p.add_argument("--error-floor", type=float, default=0.0, help="fractional flux error added in quadrature")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-draws", type=int, default=500)
    p.add_argument("--no-mfrac", action="store_true",
                   help="skip the FSPS call for the surviving-mass fraction (logmass is then mass formed)")
    p.add_argument("--timeout-min", type=float, default=150.0, help="per-object wall-clock limit")
    p.add_argument("--emulator", default=None, help="emulator .npy (default: data/parrot_v4_...npy)")
    return p.parse_args(argv)


def build_obs(row, bands, cfg):
    from sedpy.observate import load_filters
    flux = np.array([row[b] for b in bands], float)
    err = np.array([row[b + "_e"] for b in bands], float)
    mask = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    mask &= ~np.isin(bands, cfg["mask_bands"])
    flux = np.where(mask, flux, 0.0)
    err = np.where(mask, err, 1e30)
    if cfg["error_floor"] > 0:
        err = np.where(mask, np.hypot(err, cfg["error_floor"] * np.abs(flux)), err)
    scale = cfg["sed_flux_scale"] * 1e-9 / 3631.0  # nJy -> maggies, times flux scale
    from prospect.utils.obsutils import fix_obs
    z = float(row["_z"])
    filters = load_filters([FILTER_MAP[b] for b in bands])
    return fix_obs({"filters": filters,
                    "wave_effective": np.array([f.wave_effective for f in filters]),
                    "phot_mask": mask, "maggies": flux * scale, "maggies_unc": err * scale,
                    "wavelength": None, "spectrum": None, "logify_spectrum": False,
                    "redshift": z, "zred": z})


def get_model(obs, bands, cfg):
    from .emulator import build_model_emulator
    key = (tuple(bands), round(obs["zred"], 6))
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = build_model_emulator(obs=obs, emulfp=cfg["emulator"],
                                           zred_sigma=cfg["zred_sigma"], fixed=cfg["fixed"])
    return _CACHE[key]


def get_fsps():
    if "fsps" not in _CACHE:
        from .sps import build_sps_fsps
        _CACHE["fsps"] = build_sps_fsps(zcontinuous=2, compute_vega_mags=False, interp_type="logarithmic")
    return _CACHE["fsps"]


def surviving_fraction(obs, params):
    """mfrac at the best-fit parameters from direct FSPS (as in the paper extraction)."""
    from .fsps_model import build_model_fsps
    sps = get_fsps()
    model = build_model_fsps(obs=obs, sps=sps)
    params = dict(params)
    for name in model.free_params:
        if name == "massmet":
            params[name] = np.array([params["massmet_1"], params["massmet_2"]])
        elif name == "logsfr_ratios":
            params[name] = np.array([params[f"logsfr_ratios_{i}"] for i in range(1, 7)])
    theta = np.concatenate([np.atleast_1d(params[n]) for n in model.free_params])
    _, _, mfrac = model.predict(theta, obs=obs, sps=sps)
    return float(mfrac)


def sampler_settings(obs, cfg):
    """(n_live, n_eff) for this object; bright objects can get more live points."""
    snr = float(np.sqrt(np.sum((obs["maggies"] / obs["maggies_unc"])[obs["phot_mask"]] ** 2)))
    if cfg["bright_snr"] is not None and snr >= cfg["bright_snr"]:
        return cfg["n_live_bright"], cfg["n_eff_bright"], snr
    return cfg["n_live"], cfg["n_eff"], snr


def run_nautilus(obs, model, cfg, seed, n_live, n_eff):
    from nautilus import Sampler
    from prospect.fitting import lnprobfn
    from scipy.special import logsumexp

    def likelihood(theta):
        return lnprobfn(theta, obs=obs, model=model, sps=None, noise=(None, None), nested=True)

    t0 = time.time()
    sampler = Sampler(model.prior_transform, likelihood, n_dim=model.ndim,
                      n_live=n_live, seed=seed, pass_dict=False)
    sampler.run(f_live=cfg["f_live"], n_eff=n_eff, discard_exploration=False, verbose=False)
    samples, log_w, log_l = sampler.posterior()
    log_w = np.asarray(log_w) - logsumexp(log_w)
    return np.asarray(samples), np.exp(log_w), np.asarray(log_l), time.time() - t0, sampler


def fit_one(pid, row, bands, cfg):
    from prospect.io import write_results as writer
    from .emulator import add_emulator_uncertainty
    from .posterior import summarize

    outdir = Path(cfg["outdir"])
    obs = build_obs(row, bands, cfg)
    n_live, n_eff, total_snr = sampler_settings(obs, cfg)
    model = get_model(obs, bands, cfg)
    obs = add_emulator_uncertainty(obs, model)
    seed = int(np.random.SeedSequence([cfg["seed"], int(pid)]).generate_state(1)[0])
    labels = model.theta_labels()
    h5_path = outdir / f"em-{pid}.h5"

    if h5_path.exists():
        # Sampling finished earlier but the summary did not (e.g. the worker died):
        # reuse the stored chain instead of sampling again.
        import h5py
        with h5py.File(h5_path, "r") as f:
            samples = f["sampling/chain"][:]
            weights = f["sampling/weights"][:]
            log_l = f["sampling/lnlikelihood"][:]
            t_sample = float(np.ravel(f["sampling"].attrs.get("sampling_duration", np.nan))[0])
            log_z = float(np.ravel(f["sampling/logz"][:])[-1])
        weights = weights / weights.sum()
        n_like = -1
    else:
        samples, weights, log_l, t_sample, sampler = run_nautilus(obs, model, cfg, seed, n_live, n_eff)
        log_z, n_like = float(sampler.log_z), int(sampler.n_like)
        # logwt carries log Z, as in the paper code, so the stored weights are normalized
        result = {"samples": samples, "logwt": np.log(np.clip(weights, 1e-300, None)) + log_z,
                  "logl": log_l, "logz": np.array([log_z]), "logzerr": np.array([np.nan]),
                  "information": np.array([np.nan]), "logvol": np.zeros(len(log_l)),
                  "eff": np.nan, "niter": len(log_l), "samples_id": np.arange(len(log_l)),
                  "ncall": np.ones(len(log_l), dtype=int)}
        run_params = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str))}
        writer.write_hdf5(str(h5_path), run_params, model, obs, result, None,
                          sps=None, tsample=t_sample, toptimize=0.0, overwrite=True)

    i_map = int(np.argmax(log_l))
    theta_map = samples[i_map]
    pred = np.asarray(model.predict_phot(theta_map))
    chi = (obs["maggies"] - pred) / obs["maggies_unc"]
    chi2 = float(np.sum(chi[obs["phot_mask"]] ** 2))

    zred = obs["zred"]
    if "zred" in labels:
        zred = float(np.median(samples[:, labels.index("zred")]))
    mfrac = np.nan
    if not cfg["no_mfrac"]:
        named = dict(zip(labels, theta_map))
        for n in ("zred", "log_fagn", "log_agn_tau", "dust2", "dust_index", "dust1_fraction",
                  "gas_logz", "duste_qpah", "duste_umin", "log_duste_gamma"):
            if n not in named:
                named[n] = float(np.atleast_1d(model.params[n])[0])
        obs_f = dict(obs, zred=named["zred"])
        mfrac = surviving_fraction(obs_f, named)

    rng = np.random.default_rng(seed)
    row_out, draws = summarize(samples, weights, labels, zred, flux_scale=cfg["sed_flux_scale"],
                               mfrac=mfrac, n_draws=cfg["n_draws"], rng=rng)
    row_out.update({"ID": pid, "z": float(row["_z"]), "chi2_map": chi2,
                    "n_band": int(obs["phot_mask"].sum()), "max_abs_chi": float(np.max(np.abs(chi[obs["phot_mask"]]))),
                    "sampling_time_s": t_sample, "n_like": n_like,
                    "n_live": n_live, "n_eff_target": n_eff, "total_snr": total_snr,
                    "logz": log_z, "masked_bands": ",".join(cfg["mask_bands"]),
                    "fixed": json.dumps(cfg["fixed"]), "SED_FLUX_SCALE": cfg["sed_flux_scale"]})
    pd.DataFrame([row_out]).to_csv(outdir / f"em-{pid}-params.csv", index=False)
    np.savez_compressed(outdir / f"em-{pid}-draws.npz", **draws)
    return "OK"


def worker(task_q, result_q, catalog_path, bands, cfg):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cat = pd.read_csv(catalog_path).set_index("ID", drop=False)
    cat["_z"] = cat[cfg["zcol"]]
    while True:
        pid = task_q.get()
        if pid is None:
            return
        start = time.time()
        result_q.put(("STARTED", os.getpid(), pid, start, None))
        try:
            status = fit_one(pid, cat.loc[pid], bands, cfg)
        except Exception as exc:  # keep the pool alive; record the failure
            status = f"FAILED: {exc!r}"
            with open(Path(cfg["outdir"]) / "failed.log", "a") as f:
                f.write(f"ID {pid}\n{traceback.format_exc()}\n")
        result_q.put(("FINISHED", os.getpid(), pid, start, status))


def run_pool(ids, catalog_path, bands, cfg):
    """Persistent workers with a per-object timeout (a hung fit is killed and skipped)."""
    ctx = mp.get_context("spawn")
    task_q, result_q = ctx.Queue(), ctx.Queue()
    for pid in ids:
        task_q.put(int(pid))
    status_path = Path(cfg["outdir"]) / "status.csv"
    rows, done, state, procs = [], set(), {}, {}

    def spawn():
        proc = ctx.Process(target=worker, args=(task_q, result_q, catalog_path, bands, cfg))
        proc.start()
        procs[proc.pid] = proc
        state[proc.pid] = (None, None)

    def record(pid, status, elapsed):
        rows.append({"ID": pid, "status": status, "elapsed_s": round(elapsed, 1)})
        done.add(pid)
        pd.DataFrame(rows).to_csv(status_path, index=False)
        print(f"{len(done)}/{len(ids)} ID={pid} {status} {elapsed:.0f}s", flush=True)

    for _ in range(min(cfg["nproc"], len(ids))):
        spawn()
    timeout = cfg["timeout_min"] * 60
    try:
        while len(done) < len(ids):
            try:
                events = [result_q.get(timeout=2.0)]
                while True:
                    events.append(result_q.get_nowait())
            except Empty:
                pass
            for event, wpid, pid, start, status in [e for e in events if e]:
                if pid in done or wpid not in state:
                    continue
                if event == "STARTED":
                    state[wpid] = (pid, start)
                else:
                    record(pid, status, time.time() - start)
                    state[wpid] = (None, None)
            now = time.time()
            for wpid, proc in list(procs.items()):
                pid, start = state[wpid]
                dead = not proc.is_alive()
                late = pid is not None and now - start > timeout
                if late:
                    proc.kill()
                if dead or late:
                    proc.join()
                    if pid is not None and pid not in done:
                        record(pid, "TIMEOUT" if late else "WORKER_DIED", now - start)
                    procs.pop(wpid)
                    state.pop(wpid)
                    if len(done) + len(procs) < len(ids):
                        spawn()
    finally:
        for _ in procs:
            task_q.put(None)
        for proc in procs.values():
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()


def main(argv=None):
    from .data import EMULATOR_FILE, data_path

    a = parse_args(argv)
    catalog_path = Path(a.catalog).resolve()
    cat = pd.read_csv(catalog_path)
    zcol = next(c for c in ("z_phot", "Z", "z") if c in cat.columns)
    bands = [b for b in FILTER_MAP if b in cat.columns and b + "_e" in cat.columns]
    outdir = Path(a.outdir) if a.outdir else catalog_path.parent / f"output_{catalog_path.stem}"
    outdir.mkdir(parents=True, exist_ok=True)
    fixed = {k: float(v) for k, v in (kv.split("=") for kv in a.fix.split(",") if kv)}
    mask_bands = [b.strip().upper() for b in a.mask_bands.split(",") if b.strip()]
    unknown = set(mask_bands) - set(bands)
    if unknown:
        raise SystemExit(f"--mask-bands not in catalog: {sorted(unknown)}")
    emulator = a.emulator or str(data_path(EMULATOR_FILE))
    if not Path(emulator).exists():
        raise SystemExit(f"Emulator not found: {emulator}. Run `pixi run get-data` first.")
    cfg = {"outdir": str(outdir), "sed_flux_scale": a.sed_flux_scale, "zred_sigma": a.zred_sigma,
           "n_live": a.n_live, "n_eff": a.n_eff, "bright_snr": a.bright_snr,
           "n_live_bright": a.n_live_bright, "n_eff_bright": a.n_eff_bright, "f_live": a.f_live, "mask_bands": mask_bands,
           "fixed": fixed, "error_floor": a.error_floor, "seed": a.seed, "n_draws": a.n_draws,
           "no_mfrac": a.no_mfrac, "timeout_min": a.timeout_min, "emulator": emulator,
           "zcol": zcol, "nproc": a.nproc}
    (outdir / "run_config.json").write_text(json.dumps({**cfg, "catalog": str(catalog_path),
                                                        "bands": bands}, indent=1))

    ids = cat["ID"].astype(int).to_numpy()
    if a.ids_file:
        keep = {int(v) for v in Path(a.ids_file).read_text().split()}
        ids = np.array([i for i in ids if i in keep])
    todo = [int(i) for i in ids if not (outdir / f"em-{i}-params.csv").exists()]
    print(f"{len(ids)} objects, {len(ids) - len(todo)} already done, fitting {len(todo)} "
          f"on {min(a.nproc, max(len(todo), 1))} workers; bands: {','.join(bands)}"
          + (f"; masked: {','.join(mask_bands)}" if mask_bands else ""), flush=True)
    if todo:
        run_pool(todo, str(catalog_path), bands, cfg)

    # all objects fitted in this output directory, including earlier runs with other --ids-file lists
    parts = [pd.read_csv(f) for f in sorted(outdir.glob("em-*-params.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(outdir / "all_params.csv", index=False)
        print(f"wrote {outdir / 'all_params.csv'} ({len(parts)} rows)")


if __name__ == "__main__":
    main()
