#!/usr/bin/env python3
"""FIG 1 -- system architecture block diagram. Sourced directly from the
current codebase (src/usar_sim/launch/exploration.launch.py node graph and
src/usar_nodes/usar_nodes/*.py topic wiring), not from a log -- this is a
structural diagram of what the code does, not a measurement.

IEEE single-column width (3.5in/88mm), 300dpi, 8pt font, greyscale-safe:
nodes we wrote are solid-outline white boxes, off-the-shelf components are
dashed-outline grey boxes (redundant with a text tag too, not colour-only).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif'})

FIG_W, FIG_H = 3.5, 5.4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(-1.5, 15.2)
ax.axis('off')

OURS = dict(edgecolor='black', facecolor='white', linewidth=1.1, linestyle='-')
OFFSHELF = dict(edgecolor='black', facecolor='0.85', linewidth=1.0, linestyle=(0, (3, 2)))

def box(cx, cy, w, h, label, style, tag, fontsize=5.6):
    rect = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.02,rounding_size=0.06',
        **style)
    ax.add_patch(rect)
    ax.text(cx, cy + 0.10, label, ha='center', va='center', fontsize=fontsize, linespacing=1.2)
    ax.text(cx, cy - h / 2 + 0.15, f'[{tag}]', ha='center', va='center',
            fontsize=fontsize - 1.0, style='italic')

def arrow(x0, y0, x1, y1):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=6,
                         linewidth=0.8, color='black', shrinkA=2, shrinkB=2)
    ax.add_patch(a)

def label_between(x0, y0, x1, y1, text, fontsize=5.2, dx=0.0, dy=0.0):
    ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, fontsize=fontsize,
             ha='center', va='center')

robot_x = [1.7, 5.0, 8.3]
Y_LIDAR, Y_SLAM, Y_MERGE = 14.3, 12.6, 10.8
for i, rx in enumerate(robot_x):
    name = f'r{i}'
    box(rx, Y_LIDAR, 2.1, 0.85, f'{name}/lidar', OFFSHELF, 'gz sensor')
    box(rx, Y_SLAM, 2.1, 0.85, f'{name}/slam_toolbox', OFFSHELF, 'off-the-shelf')
    arrow(rx, Y_LIDAR - 0.43, rx, Y_SLAM + 0.43)
    arrow(rx, Y_SLAM - 0.43, 5.0, Y_MERGE + 0.45)

box(5.0, Y_MERGE, 3.6, 0.85, 'map_merge_node', OURS, 'ours')

Y_TOPICS = 9.2
arrow(4.2, Y_MERGE - 0.43, 2.6, Y_TOPICS + 0.35)
arrow(5.8, Y_MERGE - 0.43, 7.4, Y_TOPICS + 0.35)
label_between(4.2, Y_MERGE - 0.43, 2.6, Y_TOPICS + 0.35, '/map\n(0.05 m)', dx=-0.55, dy=0.35)
label_between(5.8, Y_MERGE - 0.43, 7.4, Y_TOPICS + 0.35, '/map_inflated\n(0.20 m)', dx=0.75, dy=0.35)

box(2.6, Y_TOPICS, 2.3, 0.7, '/map', OFFSHELF, 'topic')
box(7.4, Y_TOPICS, 2.6, 0.7, '/map_inflated', OFFSHELF, 'topic')

Y_VSENSOR, Y_VPRIOR = 7.7, 6.4
box(1.4, Y_VSENSOR, 2.1, 0.85, 'victim_sensor\nnode x3', OURS, 'ours', fontsize=5.0)
box(1.4, Y_VPRIOR, 2.1, 0.7, 'victim_prior\nnode', OURS, 'ours', fontsize=5.0)
arrow(1.4, Y_VSENSOR - 0.425, 1.4, Y_VPRIOR + 0.35)

Y_COORD = 5.0
box(5.0, Y_COORD, 4.0, 1.0, 'coordinator_node\n(frontier + utility + Hungarian)', OURS, 'ours')
arrow(7.4, Y_TOPICS - 0.35, 5.9, Y_COORD + 0.5)
arrow(1.4, Y_VPRIOR - 0.35, 3.2, Y_COORD + 0.35)

Y_PATH, Y_CTRL, Y_WATCHDOG = 3.5, 2.25, 1.0
for rx in robot_x:
    box(rx, Y_PATH, 2.0, 0.65, f'r{robot_x.index(rx)}/path', OFFSHELF, 'topic')
    box(rx, Y_CTRL, 2.2, 0.65, f'r{robot_x.index(rx)}_controller_node', OURS, 'ours', fontsize=5.0)
    box(rx, Y_WATCHDOG, 2.4, 0.65, 'cmd_vel_watchdog', OFFSHELF, 'off-the-shelf')
    arrow(rx, Y_PATH - 0.325, rx, Y_CTRL + 0.325)
    arrow(rx, Y_CTRL - 0.325, rx, Y_WATCHDOG + 0.325)

arrow(4.3, Y_COORD - 0.5, 1.9, Y_PATH + 0.33)
arrow(5.0, Y_COORD - 0.5, 5.0, Y_PATH + 0.33)
arrow(5.7, Y_COORD - 0.5, 8.1, Y_PATH + 0.33)

leg_y = -0.4
leg_ours = mpatches.FancyBboxPatch((0.25, leg_y - 0.18), 0.5, 0.32,
                                     boxstyle='round,pad=0.02', **OURS)
leg_off = mpatches.FancyBboxPatch((0.25, leg_y - 0.68), 0.5, 0.32,
                                    boxstyle='round,pad=0.02', **OFFSHELF)
ax.add_patch(leg_ours)
ax.text(0.9, leg_y - 0.02, 'node we wrote', fontsize=6, va='center')
ax.add_patch(leg_off)
ax.text(0.9, leg_y - 0.52, 'off-the-shelf / topic', fontsize=6, va='center')

fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
# No bbox_inches='tight' -- that would resize the saved figure away from the
# exact IEEE single-column width (3.5in) requested. Margins are controlled
# explicitly via subplots_adjust + axis limits above instead.
plt.savefig('paper/fig1_architecture.png', dpi=300)
print(f'saved paper/fig1_architecture.png at {FIG_W}in x {FIG_H}in, 300dpi '
      f'= {int(FIG_W*300)}x{int(FIG_H*300)}px')
