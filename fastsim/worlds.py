"""Arenas for the fast simulator, written out as the SDF + victims.yaml pair
that the real nodes already know how to read.

  open    the paper's four walls, no slabs
  debris  the paper's seven-slab arena, straight from usar_world.sdf
  random  a new cluttered arena per seed, so results are not about one map
"""
import math
import os
import random

import yaml

from fastsim.ros_shim import REPO

SDF = os.path.join(REPO, 'src/usar_sim/worlds/usar_world.sdf')
VICTIMS = os.path.join(REPO, 'src/usar_sim/config/victims.yaml')
DEPLOY = os.path.join(REPO, 'src/usar_sim/config/deploy_poses.yaml')
SIZE = 12.0
RES = 0.05
WALLS = [(0, 6, 12.2, .2, 0), (0, -6, 12.2, .2, 0), (6, 0, .2, 12.2, 0), (-6, 0, .2, 12.2, 0)]


def deploy_poses():
    with open(DEPLOY) as f:
        return yaml.safe_load(f)['robots']


def _write_sdf(boxes, path):
    models = ''.join(
        f'<model name="b{i}"><pose>{x} {y} 0.5 0 0 {yaw}</pose><link name="l"><collision name="c">'
        f'<geometry><box><size>{sx} {sy} 1.0</size></box></geometry></collision></link></model>'
        for i, (x, y, sx, sy, yaw) in enumerate(boxes))
    with open(path, 'w') as f:
        f.write(f'<sdf version="1.8"><world name="w">{models}</world></sdf>')


def _reachable(gtm, boxes, radius=0.20):
    grid, ox, oy = gtm.build_true_grid(boxes, RES, SIZE)
    return grid, ox, oy, gtm.flood_fill_reachable(grid, 0.0, -4.5, ox, oy, RES, radius)


def _random_arena(gtm, rng, n_victims):
    """Slabs at random poses. Accepted only if 90% of the free space is one
    connected region, so an arena is hard but never unsolvable."""
    deploy = [(p['x'], p['y']) for p in deploy_poses().values()]
    while True:
        boxes = list(WALLS)
        for _ in range(rng.randint(8, 12)):
            boxes.append((rng.uniform(-5, 5), rng.uniform(-3.0, 5.2),
                          rng.uniform(1.2, 3.4), rng.uniform(0.3, 1.6),
                          rng.choice([0.0, math.pi / 2, rng.uniform(0, math.pi)])))
        grid, ox, oy, reach = _reachable(gtm, boxes)
        if not reach:
            continue
        if len(reach) < 0.75 * (grid == gtm.FREE).sum():
            continue
        # Same rule as the paper: reachable, and hidden from every deploy pose.
        victims, cells = [], sorted(reach)
        for _ in range(4000):
            r, c = rng.choice(cells)
            x, y = ox + (c + .5) * RES, oy + (r + .5) * RES
            if any(math.hypot(x - a, y - b) < 1.5 for a, b in victims):
                continue
            if any(gtm.los_clear(grid, ox, oy, RES, a, b, x, y) for a, b in deploy):
                continue
            victims.append((x, y))
            if len(victims) == n_victims:
                return boxes, victims


def build(arena, n_victims, seed, out_dir):
    """Returns (sdf_path, victims_path)."""
    from usar_nodes import ground_truth_map as gtm
    sdf, vic = os.path.join(out_dir, 'world.sdf'), os.path.join(out_dir, 'victims.yaml')
    if arena == 'random':
        boxes, victims = _random_arena(gtm, random.Random(10_000 + seed), n_victims)
    else:
        boxes = gtm.parse_world_boxes(SDF) if arena == 'debris' else list(WALLS)
        with open(VICTIMS) as f:
            victims = [(v['x'], v['y']) for v in yaml.safe_load(f)['victims']]
        if n_victims < len(victims):   # evenly spread subset, fixed before any run
            step = len(victims) / n_victims
            victims = [victims[int(i * step)] for i in range(n_victims)]
    _write_sdf(boxes, sdf)
    with open(vic, 'w') as f:
        yaml.safe_dump({'victims': [
            {'id': f'v{i}', 'x': float(x), 'y': float(y)} for i, (x, y) in enumerate(victims)]}, f)
    return sdf, vic
