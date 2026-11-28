"""Locate and download the external data files used by the fitter.

Two files from the public Mathews et al. (2023) repository
(https://github.com/elijahmathews/MathewsEtAl2023) are needed:

- ``parrot_v4_obsphot_512n_5l_24s_00z24.npy``: the stitched Parrot emulator;
- ``gallazzi_05_massmet.txt``: the Gallazzi et al. (2005) mass-metallicity
  relation used by the stellar mass-metallicity prior.

They are looked up in ``$PHOTOIFU_DATA`` if set, otherwise in ``data/`` at the
repository root. Download them with ``pixi run get-data`` (or
``python -m photoifu.fitting.data``).

FSPS also needs its data directory (``SPS_HOME``). ``pixi run get-fsps`` (or
``python -m photoifu.fitting.data --fsps``) checks out the FSPS commit used for
the paper, which matches the FSPS code compiled into python-fsps 0.4.7; newer
FSPS data files cannot be read by that version.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

EMULATOR_FILE = "parrot_v4_obsphot_512n_5l_24s_00z24.npy"
FSPS_URL = "https://github.com/cconroy20/fsps.git"
FSPS_COMMIT = "82a873508d500ca353bbb922459bf928498f7a72"  # v3.2-61, 2024 May 31

FILES = {
    EMULATOR_FILE: (
        "https://media.githubusercontent.com/media/elijahmathews/MathewsEtAl2023/primary/data/"
        + EMULATOR_FILE,
        "c30e7ea0871e7b09d4c1944ef1c825917f83a52c246258fe3e916c6f512ea781",
    ),
    "gallazzi_05_massmet.txt": (
        "https://raw.githubusercontent.com/elijahmathews/MathewsEtAl2023/primary/data/"
        "gallazzi_05_massmet.txt",
        None,
    ),
}


def data_dir():
    env = os.environ.get("PHOTOIFU_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "data"


def data_path(name):
    return data_dir() / name


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force=False):
    """Download the missing data files into ``data_dir()`` and verify them."""
    target = data_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = target / name
        if path.exists() and not force:
            print(f"have {path}")
        else:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        if sha is not None and _sha256(path) != sha:
            raise RuntimeError(f"Checksum mismatch for {path}; delete it and download again.")
    print(f"data files are in {target}")


def get_fsps(target=None):
    """Check out FSPS at ``FSPS_COMMIT`` (shallow fetch of that commit only)."""
    import subprocess
    target = Path(target) if target else Path(__file__).resolve().parents[3] / "external" / "fsps"
    if (target / ".git").exists():
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head == FSPS_COMMIT:
            print(f"have FSPS {FSPS_COMMIT[:7]} in {target}")
            return
        raise SystemExit(f"{target} holds FSPS {head[:7]}, not {FSPS_COMMIT[:7]}; remove it and rerun.")
    target.mkdir(parents=True, exist_ok=True)
    for cmd in (["git", "init", "-q"], ["git", "fetch", "--depth", "1", FSPS_URL, FSPS_COMMIT],
                ["git", "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(cmd, cwd=target, check=True)
    print(f"FSPS {FSPS_COMMIT[:7]} checked out in {target}")


if __name__ == "__main__":
    if "--fsps" in sys.argv:
        get_fsps()
    else:
        download(force="--force" in sys.argv)
