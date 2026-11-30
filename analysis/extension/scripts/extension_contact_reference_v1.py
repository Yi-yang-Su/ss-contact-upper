"""Replay the registered Phase 5 float32 squared distance for contact classification.

The 512x512 tiled contraction is part of the numerical definition. A
condensed-pair contraction can round to the other side of an inclusive cutoff.
AP retains its separate Euclidean-distance calculation in its verifier.
"""
import numpy as np


def squared_contact_pairs(coordinates, indices):
    points = np.asarray(coordinates, dtype=np.float32)[indices]
    count = len(points)
    distances = np.empty((count, count), dtype=np.float32)
    block_size = 512
    for row in range(0, count, block_size):
        left = points[row:row + block_size]
        for col in range(row, count, block_size):
            right = points[col:col + block_size]
            delta = left[:, None, :] - right[None, :, :]
            distances[row:row + len(left), col:col + len(right)] = np.einsum(
                "ijk,ijk->ij", delta, delta, optimize=True
            )
    return distances[np.triu_indices(count, k=1)]
