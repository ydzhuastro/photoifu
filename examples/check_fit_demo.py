#!/usr/bin/env python
"""Compare the `pixi run demo-fit` results with the fits in the PhotoIFU paper.

The eight demo pixels of JADES 206183 (the Cosmic Ember) span F444W S/N = 6-890.
The paper values are posterior medians from the production run. A new fit agrees
when the paper median falls inside the new 16th-84th percentile interval; small
differences come from the stochastic sampling.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
new = pd.read_csv(ROOT / "outputs" / "fit_demo" / "all_params.csv").set_index("ID")
ref = pd.read_csv(ROOT / "data" / "fit_demo_206183_paper.csv").set_index("ID")

n_in = n_tot = 0
for col in ["logmass", "dust2", "gas_logz"]:
    print(f"\n{col}:  ID   paper    new [16th, 84th]")
    for i, paper in ref[col].items():
        med, lo, hi = new.loc[i, [col, col + "_e", col + "_E"]]
        inside = lo <= paper <= hi
        n_in += inside
        n_tot += 1
        print(f"  {i:6d} {paper:7.3f} {med:7.3f} [{lo:.3f}, {hi:.3f}] {'ok' if inside else '--'}")
print(f"\n{n_in}/{n_tot} paper values inside the new 68% intervals "
      "(expect most; a few misses are normal sampling noise)")
