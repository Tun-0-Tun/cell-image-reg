"""Computational cost of one registration (stage E1.3 of the plan).

Preprocessing is timed separately from the solve, because contour extraction
and the boundary correspondence are common to every method and would otherwise
hide the difference between them.  Model inference is reported both per pair
and batched, since batching is the whole point of a learned surrogate.
"""

from __future__ import annotations

import platform
import time

import numpy as np
import pandas as pd

from . import sequences
from .contours.extract import boundary_displacement
from .fem.mesh import mesh_polygon
from .fem.operator import (
    FEMConfig,
    rasterize_boundary,
    smooth_boundary,
    solve_pair,
    truncate_modes,
)
from .fem.solve import solve_dirichlet
from .operators import Operator

__all__ = ["benchmark", "device_description"]


def device_description(device: str) -> str:
    if device == "cuda":
        try:
            import torch

            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    if device == "mps":
        return f"Apple GPU ({platform.machine()})"
    return f"CPU ({platform.processor() or platform.machine()})"


def _release(device: str) -> None:
    """Drop cached allocator blocks between operators."""
    import gc

    gc.collect()
    try:
        import torch

        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except ImportError:
        pass


def _time(fn, repeats: int) -> tuple[float, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return float(np.mean(samples)), float(np.std(samples))


def benchmark(
    operators: list[Operator],
    source: str = "Series015",
    n_pairs: int = 10,
    repeats: int = 3,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    batch_size: int = 8,
) -> pd.DataFrame:
    """Time preprocessing, FEM solve and model inference on real frame pairs."""
    cfg = cfg or FEMConfig()
    masks = sequences.load_masks(source)
    n_pairs = min(n_pairs, len(masks) - 1)
    shape = masks.shape[1:]

    records: list[dict] = []

    # --- preprocessing: contour extraction, correspondence, rasterisation
    def preprocess() -> None:
        for t in range(n_pairs):
            nodes, values = boundary_displacement(masks[t + 1], masks[t], cfg.n_points)
            rasterize_boundary(nodes, values, shape)

    pre_mean, pre_std = _time(preprocess, repeats)
    pre_per_pair = pre_mean / n_pairs

    # Cache the boundary data so the solve timings exclude preprocessing.
    boundary = [boundary_displacement(masks[t + 1], masks[t], cfg.n_points) for t in range(n_pairs)]

    for operator in operators:
        if operator.kind == "fem":

            def solve(harmonics=operator.harmonics) -> None:
                for nodes, values in boundary:
                    values = smooth_boundary(values, harmonics)
                    mesh_nodes, triangles = mesh_polygon(nodes, cfg.mesh_size)
                    solve_dirichlet(
                        mesh_nodes,
                        triangles,
                        nodes,
                        values,
                        cfg.young,
                        cfg.poisson,
                        solver=cfg.solver,
                    )

            mean, std = _time(solve, repeats)
            note = f"solver={cfg.solver}"
            if operator.modes is not None:
                # Grid interpolation is excluded for every FEM row alike; FEM-T
                # adds only the FFT truncation of the already rasterised field.
                grids = [solve_pair(masks[t + 1], masks[t], cfg) for t in range(n_pairs)]
                t_mean, _ = _time(
                    lambda grids=grids, k=operator.modes: [truncate_modes(g, k) for g in grids],
                    repeats,
                )
                mean += t_mean
                note += f", incl. truncation {1e3 * t_mean / n_pairs:.2f} ms"
            records.append(
                {
                    "operator": operator.name,
                    "label": operator.label,
                    "device": device_description("cpu"),
                    "preprocess_ms": 1e3 * pre_per_pair,
                    "solve_ms": 1e3 * mean / n_pairs,
                    "solve_std_ms": 1e3 * std / n_pairs,
                    "batched_ms": None,
                    "total_ms": 1e3 * (pre_per_pair + mean / n_pairs),
                    "note": note,
                }
            )
            continue

        import torch

        from .models import get_spec, load_checkpoint

        model = load_checkpoint(operator.model, operator.checkpoint, device)
        spec = get_spec(operator.model)
        channels = spec.in_channels
        batch = torch.randn(1, channels, *shape, device=device)
        many = torch.randn(min(batch_size, n_pairs), channels, *shape, device=device)

        def sync() -> None:
            if device == "cuda":
                torch.cuda.synchronize()

        with torch.no_grad():
            model(batch)  # warm up kernels / autotuning
            sync()

            # Bind the loop variables as defaults: the closures outlive the
            # iteration only in the linter's view, but binding costs nothing.
            def single(model=model, batch=batch) -> None:
                for _ in range(n_pairs):
                    model(batch)
                sync()

            def batched(model=model, many=many) -> None:
                model(many)
                sync()

            mean, std = _time(single, repeats)
            batch_mean, _ = _time(batched, repeats)

        records.append(
            {
                "operator": operator.name,
                "label": operator.label,
                "device": device_description(device),
                "preprocess_ms": 1e3 * pre_per_pair,
                "solve_ms": 1e3 * mean / n_pairs,
                "solve_std_ms": 1e3 * std / n_pairs,
                "batched_ms": 1e3 * batch_mean / many.shape[0],
                "total_ms": 1e3 * (pre_per_pair + mean / n_pairs),
                "note": f"batch={many.shape[0]}",
            }
        )

        # Each operator holds a model and two full-frame batches; on a shared or
        # small GPU, keeping all of them alive across the loop is what runs it
        # out of memory.
        del model, batch, many
        _release(device)

    return pd.DataFrame.from_records(records)
