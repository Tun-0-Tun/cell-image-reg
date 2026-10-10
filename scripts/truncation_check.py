"""Does spectral truncation of a discontinuous FEM target reproduce the plateau?

Takes the FEM fields, keeps only the lowest K Fourier modes (an "ideal network that
learned FEM exactly but sees K modes") and computes its depth-of-deviation profile
as in ``cellreg depth-profile``.  Two targets: zero outside the nucleus ("zero") and
continued to the frame by zero-valued frame-edge nodes ("extended").
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import griddata

from cellreg import sequences
from cellreg.contours.extract import boundary_displacement
from cellreg.eval_robustness import DEPTH_BINS
from cellreg.fem.mesh import mesh_polygon
from dataclasses import replace

from cellreg.fem.operator import FEMConfig, solve_pair
from cellreg.fem.solve import solve_dirichlet
from cellreg.perturb import PERTURBATIONS, perturbed_masks

PERTS = ["linear_diff_-2", "linear_diff_2", "trig3", "nonlinear2"]
MODES = [None, 16, 24]  # None = no truncation: "zero" is the published FEM target
TARGETS = ("zero", "extended", "taper", "elastic")
TAPER_PX = 24  # width of the outside layer over which "taper" decays to 0


def frame_edge_nodes(height: int, width: int, step: int = 8) -> np.ndarray:
    """Nodes along the frame perimeter, in the 1-based (x, y) grid of _interpolate_to_grid."""
    xs = np.arange(1, width + 1, step, dtype=float)
    ys = np.arange(1, height + 1, step, dtype=float)
    top = np.column_stack([xs, np.ones_like(xs)])
    bottom = np.column_stack([xs, np.full_like(xs, height)])
    left = np.column_stack([np.ones_like(ys), ys])
    right = np.column_stack([np.full_like(ys, width), ys])
    corners = np.array([[1, 1], [width, 1], [1, height], [width, height]], dtype=float)
    return np.unique(np.vstack([top, bottom, left, right, corners]), axis=0)


def _grid(nodes, u, height, width):
    gx, gy = np.meshgrid(np.arange(1, width + 1), np.arange(1, height + 1))
    return np.stack(
        [np.nan_to_num(griddata((nodes[:, 0], nodes[:, 1]), u[:, c], (gx, gy),
                                method="linear", fill_value=0.0)) for c in range(2)],
        axis=-1,
    )


def taper_extension(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep the FEM field on the nucleus unchanged; outside, copy the nearest contour value
    and fade it smoothly to 0 over TAPER_PX.  Continuous across the contour, and unlike
    "extended" it cannot touch the interior."""
    mask = np.asarray(mask, dtype=bool)
    dist, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    weight = np.clip(1.0 - dist / TAPER_PX, 0.0, 1.0) ** 2
    return np.where(mask[..., None], field, field[iy, ix] * weight[..., None])


def fem_pair(mask_domain, mask_target, cfg: FEMConfig) -> dict[str, np.ndarray]:
    """One FEM solve, both targets: as in fem.operator.solve_pair, and with edge nodes."""
    nodes_b, values_b = boundary_displacement(mask_domain, mask_target, cfg.n_points)
    nodes, triangles = mesh_polygon(nodes_b, cfg.mesh_size)
    u = solve_dirichlet(nodes, triangles, nodes_b, values_b,
                        young=cfg.young, poisson=cfg.poisson, solver=cfg.solver)
    height, width = np.asarray(mask_domain).shape
    edge = frame_edge_nodes(height, width)
    zero = _grid(nodes, u, height, width)
    return {
        "zero": zero,
        "extended": _grid(np.vstack([nodes, edge]), np.vstack([u, np.zeros_like(edge)]),
                          height, width),
        "taper": taper_extension(zero, ~np.asarray(mask_domain, dtype=bool)),
        "elastic": solve_pair(mask_domain, mask_target, replace(cfg, extension="elastic")),
    }


def sequence_fields(masks, cfg) -> dict[str, np.ndarray]:
    """Entry t: field on the nucleus of frame t+1 mapping it onto frame t (as in fem.operator)."""
    pairs = [fem_pair(masks[t + 1], masks[t], cfg) for t in range(len(masks) - 1)]
    return {k: np.stack([p[k] for p in pairs]) for k in TARGETS}


def truncate(field: np.ndarray, modes: int | None) -> np.ndarray:
    """Keep the lowest Fourier modes per component, exactly as neuralop 0.2.0 SpectralConv2d.

    There ``half = modes // 2``; along the full axis the slices ``[:half]`` and
    ``[-half:]`` are kept, along the rfft axis ``[:half]`` (no +1).  Neither FNO nor U-NO
    here uses domain padding.
    """
    if modes is None:
        return field
    half = modes // 2
    out = np.empty_like(field)
    for c in range(2):
        spec = np.fft.rfft2(field[..., c])
        keep = np.zeros(spec.shape, dtype=bool)
        keep[:half, :half] = True
        keep[-half:, :half] = True
        out[..., c] = np.fft.irfft2(np.where(keep, spec, 0), s=field[..., c].shape)
    return out


def main() -> None:
    cfg = FEMConfig()
    records = []
    for seq in sequences.resolve(None):
        # Stored masks are True on the BACKGROUND (contour_image inverts them), so the
        # nucleus is ~mask; the field is posed on the nucleus of frame t+1.
        clean = sequences.load_masks(seq.source).astype(bool)
        u_clean = sequence_fields(clean, cfg)
        inside_clean = ~clean[1:]
        depth_clean = np.stack([ndimage.distance_transform_edt(f) for f in inside_clean])
        for name in PERTS:
            stack, _ = perturbed_masks(seq.source, name, clean, prefer="stored")
            stack = stack.astype(bool)
            u_pert = sequence_fields(stack, cfg)
            interior = ~clean[1:] & ~stack[1:]
            depth = np.stack([ndimage.distance_transform_edt(f) for f in interior])
            for target in TARGETS:
                for modes in MODES:
                    tc = np.stack([truncate(f, modes) for f in u_clean[target]])
                    tp = np.stack([truncate(f, modes) for f in u_pert[target]])
                    deviation = np.linalg.norm(tp - tc, axis=-1)
                    repr_err = np.linalg.norm(tc - u_clean[target], axis=-1)
                    for low, high in DEPTH_BINS:
                        where = interior & (depth >= low) & (depth < high)
                        where_c = inside_clean & (depth_clean >= low) & (depth_clean < high)
                        if where.sum() < 50:
                            continue
                        records.append(dict(
                            sid=seq.sid, target=target,
                            modes="none" if modes is None else modes,
                            perturbation=PERTURBATIONS[name].label,
                            depth_min=low, depth_max=high,
                            deviation=float(deviation[where].mean()),
                            repr_error=float(repr_err[where_c].mean()),
                        ))
            print(seq.sid, name, flush=True)

    table = pd.DataFrame.from_records(records)
    table.to_csv("truncation_check.csv", index=False)
    pd.set_option("display.width", 250)
    for col in ("deviation", "repr_error"):
        print(f"\n== {col} ==")
        print(table.pivot_table(index=["perturbation", "depth_min"],
                                columns=["target", "modes"], values=col).round(4))


if __name__ == "__main__":
    main()
