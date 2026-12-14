#!/usr/bin/env python3
"""FIG 2 (replacement) -- three conditions side by side, M1 vs B2 only
(B1/B3 cut from the paper).
  Panel 1: open room, logs/taskE_campaign.csv (canonical rows, n=5, 240s).
  Panel 2: debris world, euclidean kernel, logs/taskH_campaign.csv
           (canonical rows, n=8, 240s, suppression_mode=hard).
  Panel 3: debris world, geodesic kernel, M1 from logs/taskI_campaign.csv
           (kernel_mode=geodesic, n=7 -- seed1 excluded, exhausted all 4
           retries on a startup-gate failure unrelated to the kernel
           change, never a real result) vs the SAME taskH B2 data as
           panel 2 (B2 was not re-run for taskI, per instruction).

Each panel plots coverage_pct_final (left y-axis) and stagnation_warnings
(right y-axis, twin) as grouped bars per mode, mean with std error bars,
per-seed points overlaid. Coverage and stagnation y-limits are shared
ACROSS all three panels (not independently autoscaled) so bar heights are
directly comparable panel to panel, not a scaling artifact.
"""
import csv
import statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif'})

COLOR = {'M1': '#0B6E4F', 'B2': '#D98324'}
MODES = ['M1', 'B2']


def canonical(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        base = r['run_id'].split('_retry')[0]
        out[base] = r
    return out


def series(canon, mode, seeds, field):
    """Skips rows with no value AND rows that never recovered from an
    aborted attempt (aborted=True on the canonical/last-attempt row) --
    a harness failure is not a real outcome, same convention as
    scripts/analyze_taskI.py."""
    vals = []
    for s in seeds:
        row = canon.get(f'{mode}_seed{s}')
        if row is None:
            continue
        if row.get('aborted', 'False') == 'True':
            continue
        v = row.get(field, '')
        if v != '':
            vals.append(float(v))
    return vals


PANELS = [
    ('open room\n(euclidean)', 'logs/taskE_campaign.csv', None,
     range(1, 6), 5, 240),
    ('debris\n(euclidean)', 'logs/taskH_campaign.csv', None,
     range(1, 9), 8, 240),
    ('debris\n(geodesic)', 'logs/taskI_campaign.csv', 'logs/taskH_campaign.csv',
     range(1, 9), '7*/8', 240),
]

panel_data = []
cov_all, stag_all = [], []
for label, m1_path, b2_path, seeds, n, cap in PANELS:
    m1_canon = canonical(m1_path)
    b2_canon = canonical(b2_path if b2_path else m1_path)
    d = {
        'M1': {'cov': series(m1_canon, 'M1', seeds, 'coverage_pct_final'),
               'stag': series(m1_canon, 'M1', seeds, 'stagnation_warnings')},
        'B2': {'cov': series(b2_canon, 'B2', seeds, 'coverage_pct_final'),
               'stag': series(b2_canon, 'B2', seeds, 'stagnation_warnings')},
    }
    cov_all += d['M1']['cov'] + d['B2']['cov']
    stag_all += d['M1']['stag'] + d['B2']['stag']
    panel_data.append((label, n, cap, d))

cov_ymax = max(cov_all) * 1.15
stag_ymax = max(stag_all) * 1.15

fig, axes = plt.subplots(1, 3, figsize=(5.2, 2.5), dpi=300)

bar_w = 0.32
for panel_i, (label, n, cap, d) in enumerate(panel_data):
    ax = axes[panel_i]
    ax2 = ax.twinx()
    x = [0, 1]  # M1, B2

    cov_means = [stats.mean(d[m]['cov']) if d[m]['cov'] else 0.0 for m in MODES]
    cov_stds = [stats.stdev(d[m]['cov']) if len(d[m]['cov']) > 1 else 0.0 for m in MODES]
    stag_means = [stats.mean(d[m]['stag']) if d[m]['stag'] else 0.0 for m in MODES]
    stag_stds = [stats.stdev(d[m]['stag']) if len(d[m]['stag']) > 1 else 0.0 for m in MODES]

    cov_lower = [min(s, mn) for mn, s in zip(cov_means, cov_stds)]
    stag_lower = [min(s, mn) for mn, s in zip(stag_means, stag_stds)]

    cov_x = [xi - bar_w / 2 - 0.02 for xi in x]
    stag_x = [xi + bar_w / 2 + 0.02 for xi in x]

    ax.bar(cov_x, cov_means, width=bar_w,
           yerr=[cov_lower, cov_stds], capsize=2.5,
           color=[COLOR[m] for m in MODES], edgecolor='black',
           linewidth=0.7, error_kw=dict(linewidth=0.6), zorder=2)
    ax2.bar(stag_x, stag_means, width=bar_w,
            yerr=[stag_lower, stag_stds], capsize=2.5,
            color=[COLOR[m] for m in MODES], edgecolor='black',
            linewidth=0.7, hatch='///', error_kw=dict(linewidth=0.6),
            zorder=2)

    for i, mode in enumerate(MODES):
        cov_vals = d[mode]['cov']
        jitter = [cov_x[i] + (j - (len(cov_vals) - 1) / 2) * 0.035
                  for j in range(len(cov_vals))]
        ax.scatter(jitter, cov_vals, color='black', s=5, zorder=3, marker='o')

        stag_vals = d[mode]['stag']
        jitter2 = [stag_x[i] + (j - (len(stag_vals) - 1) / 2) * 0.035
                   for j in range(len(stag_vals))]
        ax2.scatter(jitter2, stag_vals, color='black', s=5, zorder=3, marker='^')

    ax.set_ylim(0, cov_ymax)
    ax2.set_ylim(0, stag_ymax)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks(x)
    ax.set_xticklabels(MODES, fontsize=7)
    ax.set_title(f'{label} (n={n}, {cap}s)', fontsize=6.6)
    ax.tick_params(axis='y', labelsize=6)
    ax2.tick_params(axis='y', labelsize=6)

    if panel_i == 0:
        ax.set_ylabel('Coverage (%)', fontsize=6.5)
    else:
        ax.set_yticklabels([])
    if panel_i == len(panel_data) - 1:
        ax2.set_ylabel('Stagnation events', fontsize=6.5)
    else:
        ax2.set_yticklabels([])

legend_elems = [
    Patch(facecolor=COLOR['M1'], edgecolor='black', label='M1'),
    Patch(facecolor=COLOR['B2'], edgecolor='black', label='B2'),
    Patch(facecolor='white', edgecolor='black', label='Coverage %'),
    Patch(facecolor='white', edgecolor='black', hatch='///', label='Stagnation events'),
]
fig.legend(handles=legend_elems, loc='lower center', ncol=4, fontsize=6,
           frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.4,
           columnspacing=0.8, handletextpad=0.4)

fig.suptitle('Coverage / stagnation across environment and kernel (M1 vs B2)',
             fontsize=6.8, y=0.99)
fig.text(0.5, 0.90,
         '*panel 3 M1: n=7 of 8 (seed1 excluded, harness startup-gate failure); '
         'B2 reused from panel 2, not re-run',
         ha='center', fontsize=4.8, style='italic')
fig.subplots_adjust(left=0.09, right=0.92, top=0.78, bottom=0.24, wspace=0.15)
plt.savefig('paper/fig2_three_conditions.png', dpi=300)
print('saved paper/fig2_three_conditions.png')

for label, n, cap, d in panel_data:
    m1c, b2c = d['M1']['cov'], d['B2']['cov']
    print(f'{label.replace(chr(10), " ")}: M1={stats.mean(m1c):.2f} '
          f'B2={stats.mean(b2c):.2f} -> '
          f'{"M1 wins" if stats.mean(m1c) > stats.mean(b2c) else "B2 wins"}')
