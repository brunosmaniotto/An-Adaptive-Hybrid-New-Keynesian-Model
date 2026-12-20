"""A new shock every quarter.

Every other exhibit of the paper is one surprise from a chosen state. Here an
innovation to the cost-push shock, to the natural rate, or to both arrives in
every quarter, under the baseline rule and calibration, from the resting share.
The solver is the paper's: at each innovation the rational agents plan again
from the state reached, expecting no further innovations.

Each row is one kind and size of shock. Sizes are the standard deviation of the
innovation, in points at an annual rate. For each row the script runs RUNS
sequences of QUARTERS quarters after BURN quarters that are dropped, and
reports, pooled over the runs:

  the standard deviation and first autocorrelation of inflation and the
    standard deviation of the output gap, with switching and with the share on
    the target frozen at its resting value on the same shocks;
  the average and the lowest share on the target;
  the fraction of quarters with the share below one half and below theta_star,
    the share above which a rule with no response to inflation gives a unique
    bounded solution (Proposition 1 with phi_pi = 0);
  the spells below each level: how many per century, their average length and
    the longest, in quarters;
  the standard error across runs of the average share and of the time below
    one half;
  the number of quarters in which the solver did not converge.

Rows:
  pass_*   cost-push shocks that are gone next quarter (persistence 0)
  pers_*   cost-push shocks with persistence 0.5
  dem_*    natural-rate shocks with persistence 0.9
  mix      passing cost-push shocks and natural-rate shocks together, sized so
           that inflation is about as volatile and as persistent as US consumer
           prices in 1992 to 2019. A yardstick for what an ordinary size is,
           not a fit.
  *_others, *_naive   the same shocks with the two other versions of what the
           rational agents know
  mix_nocost          the same shocks with no attention cost

The yardstick file gives the standard deviation and first autocorrelation of
quarterly consumer price inflation at an annual rate, 1992Q1 to 2019Q4, from
data/raw/survey/survey_panel_cpi_full.csv.

Run from the project root (about ten minutes on eight cores):
    python code/simulations/section_4_rebuild/repeated_shocks.py
Writes output/simulations/section_4_rebuild/repeated_shocks.csv,
repeated_shocks_yardstick.csv and repeated_shocks_paths.npz
"""
import sys
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner             # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
THETA_STAR = (1 - P['phi_y'] / (P['kappa'] + P['beta'] * P['phi_y'])) / (1 - P['lambda_fire'])
RUNS, QUARTERS, BURN, SEED = 20, 1000, 40, 2026

#        key            rho_u  cost-push  natural rate  knowledge    attention cost
ROWS = (('pass_1',       0.0,   1.0,       0.0,          'switching', True),
        ('pass_2',       0.0,   2.0,       0.0,          'switching', True),
        ('pers_025',     0.5,   0.25,      0.0,          'switching', True),
        ('pers_05',      0.5,   0.5,       0.0,          'switching', True),
        ('pers_1',       0.5,   1.0,       0.0,          'switching', True),
        ('dem_05',       0.5,   0.0,       0.5,          'switching', True),
        ('dem_1',        0.5,   0.0,       1.0,          'switching', True),
        ('dem_15',       0.5,   0.0,       1.5,          'switching', True),
        ('mix',          0.0,   1.8,       1.0,          'switching', True),
        ('pers_05_others', 0.5, 0.5,       0.0,          'others',    True),
        ('pers_05_naive',  0.5, 0.5,       0.0,          'naive',     True),
        ('mix_others',   0.0,   1.8,       1.0,          'others',    True),
        ('mix_naive',    0.0,   1.8,       1.0,          'naive',     True),
        ('mix_nocost',   0.0,   1.8,       1.0,          'switching', False))
PATHS = ('mix', 'pers_05', 'dem_1')        # rows whose first run is kept for the figure


def one(job):
    """One run. The draws depend on the run only, so every row sees the same
    sequence scaled by its sizes, and the frozen share sees the same shocks."""
    rho_u, su, sr, knowledge, cost, frozen, run = job
    rng = np.random.default_rng(SEED + run)
    T = BURN + QUARTERS
    eu = rng.standard_normal(T) * su / 400.0
    er = rng.standard_normal(T) * sr / 400.0
    eu[0] = er[0] = 0.0
    eps = EPS if cost else 0.0
    rest = REST if cost else 0.5
    lr = WindowLearner(P['k'], 0.0 if frozen else P['eta'], eps, PS, G, rest)
    r = solve(P, T, eu=eu, er=er, rho_u=rho_u, rho_r=0.9, learner=lr, knowledge=knowledge)
    return 400 * (r.pi[BURN:] - PS), 100 * r.y[BURN:], r.theta[BURN:].copy(), r.n_failed


def spells(below):
    out, n = [], 0
    for b in below:
        if b:
            n += 1
        elif n:
            out.append(n); n = 0
    if n:
        out.append(n)
    return out


def moments(res):
    pi = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    ac = float(np.mean([np.corrcoef(r[0][:-1], r[0][1:])[0, 1] for r in res]))
    return float(pi.std()), ac, float(y.std())


def main():
    rows, paths = [], {}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        for key, rho_u, su, sr, knowledge, cost in ROWS:
            res = list(ex.map(one, [(rho_u, su, sr, knowledge, cost, False, n) for n in range(RUNS)]))
            sd, ac, sdy = moments(res)
            th = np.concatenate([r[2] for r in res])
            row = dict(row=key, rho_u=rho_u, size_costpush=su, size_natural=sr, knowledge=knowledge,
                       attention_cost=cost, quarters=len(th), sd_pi=sd, ac_pi=ac, sd_y=sdy,
                       share_mean=float(th.mean()), share_min=float(th.min()),
                       se_share_mean=float(np.std([r[2].mean() for r in res], ddof=1) / math.sqrt(RUNS)),
                       far_2=float((np.abs(np.concatenate([r[0] for r in res])) > 2.0).mean()),
                       n_failed=int(sum(r[3] for r in res)))
            for tag, level in (('half', 0.5), ('star', THETA_STAR)):
                sp = sum((spells(r[2] < level) for r in res), [])
                row[f'below_{tag}'] = float((th < level).mean())
                row[f'se_below_{tag}'] = float(np.std([(r[2] < level).mean() for r in res], ddof=1)
                                               / math.sqrt(RUNS))
                row[f'spells_{tag}_per_century'] = 400.0 * len(sp) / len(th)
                row[f'spell_{tag}_mean'] = float(np.mean(sp)) if sp else 0.0
                row[f'spell_{tag}_max'] = int(max(sp)) if sp else 0
            if knowledge == 'switching' and cost:
                fx = list(ex.map(one, [(rho_u, su, sr, knowledge, cost, True, n) for n in range(RUNS)]))
                row['sd_pi_fixed'], row['ac_pi_fixed'], row['sd_y_fixed'] = moments(fx)
                row['n_failed_fixed'] = int(sum(r[3] for r in fx))
                assert all(abs(r[2] - REST).max() < 1e-12 for r in fx)
                if key in PATHS:
                    paths[f'{key}|pi'] = res[0][0][:400] + 400 * PS
                    paths[f'{key}|theta'] = res[0][2][:400]
                    paths[f'{key}|pi_fixed'] = fx[0][0][:400] + 400 * PS
            rows.append(row)
            print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                        if k in ('sd_pi', 'sd_pi_fixed', 'ac_pi', 'share_mean', 'below_half', 'below_star',
                                 'spell_half_max', 'n_failed')}, flush=True)
    df = pd.DataFrame(rows)
    df['theta_star'] = THETA_STAR
    df['runs'], df['burn'] = RUNS, BURN

    cpi = pd.read_csv(ROOT / 'data' / 'raw' / 'survey' / 'survey_panel_cpi_full.csv', index_col=0)
    cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
    x = cpi['pi'].dropna().loc['1992Q1':'2019Q4']
    yard = pd.DataFrame([dict(first='1992Q1', last='2019Q4', quarters=len(x), sd_pi=float(x.std(ddof=0)),
                              ac_pi=float(np.corrcoef(x.values[:-1], x.values[1:])[0, 1]))])

    out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'repeated_shocks.csv', index=False)
    yard.to_csv(out / 'repeated_shocks_yardstick.csv', index=False)
    np.savez(out / 'repeated_shocks_paths.npz', **paths)
    pd.set_option('display.width', 250)
    print(df.round(3).to_string(index=False))
    print(yard.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
