"""Development scenes. Box 1 is marked for offline visibility diagnostics only."""

import numpy as np
from .world import World

CORNERS = ("blind", "pocket", "dogleg", "dock")


def corner(name, seed, radius):
    rng = np.random.default_rng([seed, 703, CORNERS.index(name)])
    size = np.array([20.0, 12.0, 4.0])
    if name == "dock":
        # Open loading aisle with a pallet between two long rows of stock.
        x = rng.uniform(7.0, 10.0)
        width = rng.uniform(0.7, 1.4)
        y = rng.uniform(5.6, 6.4)
        half = rng.uniform(0.4, 0.85)
        boxes = [
            [[2.0, 0.0, 0.0], [17.0, 2.5, 3.8]],
            [[x, y - half, 0.0], [x + width, y + half, 2.8]],
            [[2.0, 9.5, 0.0], [17.0, 12.0, 3.8]],
        ]
        p = [1.0, rng.uniform(5.7, 6.3), 2.0]
        g = [19.0, rng.uniform(5.7, 6.3), 2.0]
        passing = y + half + 1.0
        path = [p, [x - 1.0, passing, 2.0], [x + width + 1.0, passing, 2.0], g]
        world = World(
            name, size, np.array(boxes), np.array(p), np.array(g), np.array(path)
        )
        world.validate(radius)
        return world
    edge = rng.uniform(6.0, 6.7)
    ax = rng.uniform(6.0, 7.0)
    thick = rng.uniform(0.55, 1.1)
    gap = rng.uniform(0.8, 3.6)
    width = rng.uniform(0.55, 1.15)
    bx = ax + thick + gap
    by = edge + rng.uniform(0.25, 1.35)
    p = [1.0, rng.uniform(1.3, 2.6), 2.0]
    g = [19.0, edge + rng.uniform(-1.0, 1.0), 2.0]
    screen = [[ax, 0.0, 0.0], [ax + thick, edge, 3.9]]
    target = [[bx, by - 1.55, 0.0], [bx + width, by, 3.8]]
    path = [
        [ax - 1, edge + 1, 2.0],
        [ax + thick, edge + 1, 2.0],
        [bx, by + 1, 2.0],
        [bx + width + 0.8, by + 1, 2.0],
    ]
    boxes = [screen, target]
    if name == "pocket":
        # Follow the end of a longitudinal shelf toward a recessed pallet.
        p = [1.0, edge + rng.uniform(0.85, 1.25), 2.0]
        g = [rng.uniform(17.0, 19.0), 1.5, 2.0]
        screen[0][:2] = [3.0, 0.0]
        target[1][1] = edge - rng.uniform(1.25, 1.7)
        target[0][1] = target[1][1] - 1.55
        path = [[ax + thick, edge + 1, 2.0], [bx + width + 1, edge + 1, 2.0]]
    if name == "dogleg":
        target[0][1] = 0.0
        boxes.append([[15.0, edge - 0.5, 0.0], [15.8, 12.0, 3.9]])
        path.extend([[14.1, edge - 1.5, 2.0], [16.8, edge - 1.5, 2.0]])
    world = World(
        name, size, np.array(boxes), np.array(p), np.array(g), np.array([p, *path, g])
    )
    world.validate(radius)
    return world
