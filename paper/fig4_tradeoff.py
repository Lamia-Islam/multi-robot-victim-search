#!/usr/bin/env python3
"""FIG 4 -- coverage/victims trade-off scatter, one point per mode, from
logs/taskE_campaign.csv (canonical rows, n=5 each, 240s cap, post-fix)
ONLY. x=coverage_pct_final mean, y=victims_found mean, error bars = std on
both axes. A light connecting line runs M1-B1-B2 (the monotonic
coverage-for-victims frontier); B3 is dominated on both axes (lower
coverage AND fewer victims) and is left unconnected.
"""
import csv
import statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif'})

with open('logs/taskE_campaign.csv') as f:
    rows = list(csv.DictReader(f))
def base(r): return r.split('_retry')[0]
last = {}
for r in rows:
    last[base(r['run_id'])] = r

modes = ['M1', 'B1', 'B2', 'B3']
seeds = range(1, 6)
stats_by_mode = {}
for m in modes:
    cov = [float(last[f'{m}_seed{s}']['coverage_pct_final']) for s in seeds]
    vic = [int(last[f'{m}_seed{s}']['victims_found']) for s in seeds]
    stats_by_mode[m] = dict(
        cov_mean=stats.mean(cov), cov_std=stats.stdev(cov),
        vic_mean=stats.mean(vic), vic_std=stats.stdev(vic),
    )
    print(m, stats_by_mode[m])

fig, ax = plt.subplots(figsize=(3.5, 2.9), dpi=300)

# monotonic frontier line through M1-B1-B2, drawn first (behind markers)
frontier = ['M1', 'B1', 'B2']
fx = [stats_by_mode[m]['cov_mean'] for m in frontier]
fy = [stats_by_mode[m]['vic_mean'] for m in frontier]
ax.plot(fx, fy, color='0.6', linewidth=1.1, linestyle='-', zorder=1)

markers = {'M1': 'o', 'B1': 's', 'B2': '^', 'B3': 'D'}
for m in modes:
    d = stats_by_mode[m]
    ax.errorbar(d['cov_mean'], d['vic_mean'], xerr=d['cov_std'], yerr=d['vic_std'],
                fmt=markers[m], color='black', markersize=6, capsize=3,
                elinewidth=0.8, markerfacecolor='white' if m == 'B3' else 'black',
                zorder=3)
    dx = 1.5 if m != 'B2' else -1.5
    ha = 'left' if m != 'B2' else 'right'
    ax.annotate(m, (d['cov_mean'], d['vic_mean']), textcoords='offset points',
                xytext=(dx * 4, 6), fontsize=7.5, ha=ha)

ax.set_xlabel('Coverage % (mean, n=5)', fontsize=7.5)
ax.set_ylabel('Victims found / 5 (mean, n=5)', fontsize=7.5)
ax.tick_params(labelsize=6.5)
ax.set_title('Coverage vs. victims-found trade-off (taskE_campaign.csv)', fontsize=7)

fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.16)
plt.savefig('paper/fig4_tradeoff.png', dpi=300)
print('saved paper/fig4_tradeoff.png')
