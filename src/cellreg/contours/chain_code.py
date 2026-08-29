"""Freeman chain-code boundary tracing.

Vendored, with only cosmetic changes, from the solution code of INF4300
(Digital Image Analysis) at the University of Oslo, by Ole-Johan Skrede
(15.09.2016).  It is kept rather than replaced by ``cv2.findContours`` because
the traversal order fixes the parameterisation of the contour, and with it the
index correspondence that defines the Dirichlet datum.  Swapping the tracer
would silently change every boundary condition in the study.

Only :func:`trace_boundary` is used.
"""

from __future__ import annotations

import numpy as np

# (dx, dy) offsets per direction, for 4- and 8-connectivity.
#
#     4-connectivity              8-connectivity
#           1                       3   2   1
#           |                        \  |  /
#       2-(x,y)-0                   4-(x,y)-0
#           |                        /  |  \
#           3                       5   6   7
_OFFSETS = {
    4: ((0, 1), (-1, 0), (0, -1), (1, 0)),
    8: ((0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)),
}


def trace_boundary(
    image: np.ndarray, connectivity: int = 8, background: int = 0
) -> tuple[list[int], list[list[int]]]:
    """Trace the outer boundary of the foreground object in ``image``.

    Starts at the upper-left foreground pixel and walks clockwise until the
    first two boundary pixels repeat.

    Returns the absolute chain code and the list of ``[row, col]`` boundary
    pixels, in traversal order.
    """
    if connectivity not in _OFFSETS:
        raise ValueError("connectivity must be 4 or 8")
    offsets = _OFFSETS[connectivity]

    rows, cols = image.shape
    start = None
    for x in range(rows):
        for y in range(cols):
            if image[x, y] != background:
                start = [x, y]
                break
        if start is not None:
            break
    if start is None:
        raise ValueError("image contains no foreground pixel")

    positions: list[list[int]] = [start]
    directions: list[int] = [7 if connectivity == 8 else 0]
    search_from: list[int] = [
        (directions[0] - 6) % 8 if connectivity == 8 else (directions[0] - 3) % 4
    ]

    n = 0
    while True:
        # Stop once the walk revisits the first edge of the boundary.
        if n > 2 and positions[n - 1] == positions[0] and positions[n] == positions[1]:
            break

        x, y = positions[n]
        offset = 0
        while True:
            direction = (search_from[n] - offset) % connectivity
            dx, dy = offsets[direction]
            nx, ny = x + dx, y + dy
            if 0 <= nx < rows and 0 <= ny < cols and image[nx, ny] != background:
                break
            offset += 1

        directions.append(direction)
        positions.append([nx, ny])
        if connectivity == 4:
            search_from.append((direction - 3) % 4)
        else:
            search_from.append((direction - 6) % 8 if direction % 2 else (direction - 7) % 8)
        n += 1

    return directions[1:-1], positions
