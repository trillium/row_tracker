"""The teacher track: per picture and joint, the median of what the big models read."""

from __future__ import annotations

import warnings

import numpy as np

from ..rtmpose import MIN_SCORE
from ..track import PoseTrack

MIN_MODELS = 2  # a point only one model is sure of has nothing to be checked against, so it is left blank


def median_track(tracks: list[PoseTrack], **meta: str) -> PoseTrack:
    """One track from several readings of the same pictures. A model's point counts where its score reaches MIN_SCORE;
    the median of the points that count is kept where at least MIN_MODELS count, and its score is those models'
    median score. Only the pictures every track holds are kept."""
    if len(tracks) < MIN_MODELS:
        raise ValueError(f"a median needs at least {MIN_MODELS} tracks")
    if len({(t.width, t.height) for t in tracks}) != 1:
        raise ValueError("the tracks read pictures of different sizes")
    keys = [np.round(t.t, 3) for t in tracks]
    common = keys[0]
    for k in keys[1:]:
        common = np.intersect1d(common, k)
    rows = [np.searchsorted(k, common) for k in keys]
    xy = np.stack([t.xy[r] for t, r in zip(tracks, rows)])  # (M, N, J, 2)
    vis = np.stack([t.vis[r] for t, r in zip(tracks, rows)])  # (M, N, J)
    sure = np.nan_to_num(vis, nan=0.0) >= MIN_SCORE
    sure &= np.isfinite(xy).all(axis=-1)
    enough = sure.sum(axis=0) >= MIN_MODELS
    first = tracks[0]
    # The first track's own times, so the stamps stay the pictures' own.
    t_out = first.t[rows[0]]
    with warnings.catch_warnings():  # a joint nobody is sure of is an all-NaN slice, which is the answer here
        warnings.simplefilter("ignore", RuntimeWarning)
        mid_xy = np.nanmedian(np.where(sure[..., None], xy, np.nan), axis=0)
        mid_vis = np.nanmedian(np.where(sure, vis, np.nan), axis=0)
    out_xy = np.where(enough[..., None], mid_xy, np.nan)
    out_vis = np.where(enough, mid_vis, 0.0)
    n, j = enough.shape
    return PoseTrack(t_out, out_xy, out_vis, np.full((n, j, 3), np.nan), first.width, first.height,
                     {**first.meta, **meta})
