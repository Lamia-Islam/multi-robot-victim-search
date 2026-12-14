#!/usr/bin/env python3
"""FIG 3 -- M1 (soft suppression) vs B2, paired by seed, from
logs/taskG_campaign.csv (canonical rows, n=10 each, 400s cap). Four panels,
one per metric. Each seed drawn as a connected line from its M1 value to
its B2 value (grey line, black markers -- circle=M1, square=B2 -- so the
pairing is visible and the direction of each seed's difference is
immediate). Greyscale-safe throughout.
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif'})

with open('logs/taskG_campaign.csv') as f:
    rows = list(csv.DictReader(f))
def base(r): return r.split('_retry')[0]
last = {}
for r in rows:
    last[base(r['run_id'])] = r

seeds = list(range(1, 11))

def series(mode, field, cast=float):
    return [cast(last[f'{mode}_seed{s}'][field]) for s in seeds]

fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.7), dpi=300)

panels = [
    ('coverage_pct_final', 'Coverage (%)', axes[0, 0], False),
    ('victims_found', 'Victims found / 5', axes[0, 1], False),
    ('time_to_first_victim', 't_first (s)', axes[1, 0], True),
    ('stagnation_warnings', 'Stagnation warnings', axes[1, 1], False),
]

for field, ylabel, ax, is_tf in panels:
    if is_tf:
        m1v = [float(last[f'M1_seed{s}']['time_to_first_victim'])
               if last[f'M1_seed{s}']['time_to_first_victim'] else None for s in seeds]
        b2v = [float(last[f'B2_seed{s}']['time_to_first_victim'])
               if last[f'B2_seed{s}']['time_to_first_victim'] else None for s in seeds]
    else:
        cast = int if field in ('victims_found', 'stagnation_warnings') else float
        m1v = series('M1', field, cast)
        b2v = series('B2', field, cast)

    for i, s in enumerate(seeds):
        a, b = m1v[i], b2v[i]
        if a is None or b is None:
            continue
        ax.plot([0, 1], [a, b], color='0.55', linewidth=0.8, zorder=1)
    m1_valid = [v for v in m1v if v is not None]
    b2_valid = [v for v in b2v if v is not None]
    ax.scatter([0] * len(m1_valid), m1_valid, marker='o', color='black', s=14, zorder=2, label='M1')
    ax.scatter([1] * len(b2_valid), b2_valid, marker='s', color='black', s=14, zorder=2,
               facecolors='none', label='B2')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['M1', 'B2'], fontsize=7)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(ylabel, fontsize=6.5)
    ax.tick_params(axis='y', labelsize=6)
    if is_tf:
        ax.set_title(f't_first (n found: M1={len(m1_valid)}/10, B2={len(b2_valid)}/10)', fontsize=6.0)

axes[0, 0].legend(loc='upper right', fontsize=5.5, frameon=False, markerscale=0.8)
fig.suptitle('M1(soft) vs B2, paired by seed, taskG_campaign.csv (n=10, 400s)', fontsize=6.8)
fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.07, hspace=0.5, wspace=0.4)
plt.savefig('paper/fig3_paired_M1_B2.png', dpi=300)
print('saved paper/fig3_paired_M1_B2.png')
