"""Exposure-centred, launch-axis 3D evidence. Only the latest delivered event enters the GRU."""

import numpy as np
from .scene import CFG

SHAPE = (2, 6, 8, 8)


def voxelize(dirs, end, hit):
    """1 m longitudinal bins, 0.5 m transverse. Free samples at each longitudinal midpoint.

    This compact policy input is not an exact map. A surface overrides any free
    samples in its voxel. Unknown remains zero in both channels.
    """
    n = len(end)
    size = 6 * 8 * 8
    data = np.zeros((n, 2, size), np.uint8)
    ray = dirs[:, :, 0]
    # Surface scatter. Use left-closed bins except that a far endpoint stays in the last bin.
    rows, cols = np.nonzero(hit)
    points = dirs[rows, cols] * end[rows, cols, None]
    x = np.minimum(5, np.floor(points[:, 0]).astype(int))
    y, z = np.floor(2 * points[:, 1:] + 4).astype(int).T
    keep = (x >= 0) & (y >= 0) & (y < 8) & (z >= 0) & (z < 8)
    data[rows[keep], 0, (64 * x + 8 * y + z)[keep]] = 1
    # Sample the interiors of forward-facing rays in launch coordinates.
    ry = dirs[:, :, 1] / np.maximum(ray, 1e-8)
    rz = dirs[:, :, 2] / np.maximum(ray, 1e-8)
    for j in range(6):
        ahead = j + 0.5
        y = np.floor(2 * ahead * ry + 4).astype(np.int32)
        z = np.floor(2 * ahead * rz + 4).astype(np.int32)
        r, c = np.nonzero(
            (ray * end > ahead)
            & (end >= CFG.near)
            & (y >= 0)
            & (y < 8)
            & (z >= 0)
            & (z < 8)
        )
        data[r, 1, j * 64 + y[r, c] * 8 + z[r, c]] = 1
    data[:, 1] *= 1 - data[:, 0]
    return data.reshape(n, *SHAPE)
