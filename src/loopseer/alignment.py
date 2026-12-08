from __future__ import annotations

import math


def stage_aligned_visits(
    num_passes: int,
    ref_visits: tuple[int, ...],
    ref_passes: int = 3,
    core_start: int = 6,
    core_end: int = 18,
    n_layers: int = 24,
) -> tuple[int, ...]:
    """Map drafter feature-extraction visit indices from a reference loop count to any target depth R.

    Prelude and coda intra-stage offsets remain fixed (with delta = L_coda for the post-norm exit),
    core-exit visits lock to the final core pass, and interior core visits scale proportionally within the core.
    """
    core_len = core_end - core_start
    coda_len = n_layers - core_end
    ref_core_end = core_start + ref_passes * core_len
    ref_total = n_layers + (ref_passes - 1) * core_len
    target_core_end = core_start + num_passes * core_len

    mapped: list[int] = []
    for visit in ref_visits:
        if visit < core_start:
            mapped.append(visit)
        elif visit < ref_core_end:
            rel = visit - core_start
            p_ref, delta = divmod(rel, core_len)
            if p_ref == ref_passes - 1:
                p_target = num_passes - 1
            else:
                p_target = min(num_passes - 1, math.floor((p_ref + 0.5) * num_passes / ref_passes))
            mapped.append(core_start + p_target * core_len + delta)
        else:
            delta = coda_len if visit >= ref_total else (visit - ref_core_end)
            mapped.append(target_core_end + delta)
    return tuple(mapped)


def stage_aligned_mtp_visits(
    num_passes: int,
    core_start: int = 6,
    core_end: int = 18,
    n_layers: int = 24,
) -> tuple[int, int, int, int]:
    """Compute the four stage-aligned feature extraction visits for the built-in Inkling MTP drafter."""
    ref = (core_start - 1, core_start + 1 * (core_end - core_start) + 5, core_start + 2 * (core_end - core_start) + 11, n_layers + 2 * (core_end - core_start))
    res = stage_aligned_visits(num_passes, ref, ref_passes=3, core_start=core_start, core_end=core_end, n_layers=n_layers)
    return (res[0], res[1], res[2], res[3])


def stage_aligned_dflash_visits(
    num_passes: int,
    core_start: int = 6,
    core_end: int = 18,
    n_layers: int = 24,
) -> tuple[int, int, int, int, int]:
    """Compute the five stage-aligned feature extraction visits for the external DFlash-2 drafter."""
    core_len = core_end - core_start
    ref = (
        2,
        core_start + 2 * core_len + 1,
        core_start + 2 * core_len + 6,
        core_start + 2 * core_len + 11,
        core_start + 3 * core_len + 4,
    )
    res = stage_aligned_visits(num_passes, ref, ref_passes=3, core_start=core_start, core_end=core_end, n_layers=n_layers)
    return (res[0], res[1], res[2], res[3], res[4])
