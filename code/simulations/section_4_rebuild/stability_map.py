"""Stability map: which Taylor coefficient is needed, by state of expectations.

For fixed shares on the forecasting rules the model is linear, and the
Blanchard-Kahn count says whether a unique non-explosive solution exists.
The script tabulates the smallest Taylor coefficient that delivers one, as a
function of the share of adaptive agents on the target rule, when the others
use last inflation, trend following, or a half-half mix.

Run from the project root: python code/simulations/section_4_rebuild/stability_map.py
Writes output/simulations/section_4_rebuild/stability_map.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from stability import classify               # noqa: E402

GRID = np.round(np.arange(0.0, 8.001, 0.05), 2)


def frontier(params, shares, lam):
    ok = [classify(params, shares, x, lam=lam) == 'stable' for x in GRID]
    if all(ok):
        return 0.0
    last_bad = max(i for i, c in enumerate(ok) if not c)
    return np.inf if last_bad == len(GRID) - 1 else float(GRID[last_bad + 1])


def main():
    p = get_default_params()
    rows = []
    for lam in (0.0, 0.2, 0.35, 0.5):
        for cb in np.round(np.arange(0.0, 1.001, 0.05), 2):
            rows.append(dict(lam=lam, target_share=cb,
                             rest_last=frontier(p, (cb, 1 - cb, 0), lam),
                             rest_trend=frontier(p, (cb, 0, 1 - cb), lam),
                             rest_mixed=frontier(p, (cb, (1 - cb) / 2, (1 - cb) / 2), lam)))
    df = pd.DataFrame(rows)
    out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'stability_map.csv', index=False)
    for lam, g in df.groupby('lam'):
        print(f"share of rational agents {lam}: smallest stabilizing Taylor coefficient")
        print(g[g.target_share <= 0.4].drop(columns='lam').to_string(index=False))


if __name__ == '__main__':
    main()
