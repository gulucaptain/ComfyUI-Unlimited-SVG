"""Per-element motion from point tracks, motion-coherent grouping, and
per-group similarity transforms (scale, rotation, translation) over time."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float64)


@dataclass
class MotionResult:
    group_of: np.ndarray  # (n_elements,) group id per element; -1 = static
    transforms: Dict[int, np.ndarray]  # group id -> (T,2,3) pixel-space similarity
    n_points: np.ndarray  # tracked points per element


def sample_seeds(ids: np.ndarray, n: int, per_element: int = 64, seed: int = 0):
    """Up to ``per_element`` visible pixels per element (x, y) and their owner."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(ids >= 0)
    owners = ids[ys, xs]
    pts, own = [], []
    order = np.argsort(owners, kind="stable")
    owners, xs, ys = owners[order], xs[order], ys[order]
    bounds = np.searchsorted(owners, np.arange(n + 1))
    for e in range(n):
        a, b = bounds[e], bounds[e + 1]
        if b <= a:
            continue
        idx = np.arange(a, b)
        if len(idx) > per_element:
            idx = rng.choice(idx, per_element, replace=False)
        pts.append(np.stack([xs[idx], ys[idx]], 1) + 0.5)
        own.append(np.full(len(idx), e))
    if not pts:
        return np.zeros((0, 2), np.float32), np.zeros(0, int)
    return np.concatenate(pts).astype(np.float32), np.concatenate(own)


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    if len(src) < 3:
        if len(src) >= 1:  # translation only
            M = IDENTITY.copy()
            M[:, 2] = (dst - src).mean(0)
            return M
        return None
    M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32),
                                       method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=500)
    return None if M is None else M.astype(np.float64)


def fit_track(traj: np.ndarray, valid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T,2,3) transforms mapping frame-0 points of ``mask`` to frame t; holds last good value."""
    T = traj.shape[0]
    out = np.repeat(IDENTITY[None], T, 0)
    for t in range(1, T):
        sel = mask & valid[t]
        M = fit_similarity(traj[0, sel], traj[t, sel])
        out[t] = M if M is not None else out[t - 1]
    return out


def apply(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ M[:, :2].T + M[:, 2]


def compose(D: np.ndarray, M: np.ndarray) -> np.ndarray:
    """D o M for 2x3 affines."""
    return (np.vstack([D, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2]


def refit_incremental(flows, region_pts: np.ndarray, T: int, step_fn, grays=None, mask=None) -> np.ndarray:
    """Re-seeded frame-to-frame tracking of a rigid-ish region.

    At every step the frame-0 region points are pushed through the current
    estimate, moved one frame by optical flow, and a fresh similarity is fit.
    Unlike long point tracks this never runs out of points. When ``grays`` and
    ``mask`` are given, each step is also refined photometrically against
    frame 0 (ECC), so drift is corrected before it can accumulate.
    """
    out = np.repeat(IDENTITY[None], T, 0)
    ecc = _ECC(grays[0], mask) if grays is not None and mask is not None else None
    for t in range(1, T):
        p = apply(out[t - 1], region_pts)
        q, ok = step_fn(flows, t, p)
        D = fit_similarity(p[ok], q[ok]) if ok.sum() >= 3 else None
        out[t] = compose(D, out[t - 1]) if D is not None else out[t - 1]
        if ecc is not None:
            out[t] = ecc.refine(grays[t], out[t])
    return out


def adjacency(ids: np.ndarray, n: int) -> Dict[int, Dict[int, int]]:
    """Shared-border pixel counts between elements in the label map."""
    adj: Dict[int, Dict[int, int]] = {}
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        pa, pb = a[m], b[m]
        if len(pa) == 0:
            continue
        key = np.minimum(pa, pb).astype(np.int64) * n + np.maximum(pa, pb)
        uniq, cnt = np.unique(key, return_counts=True)
        for k, c in zip(uniq, cnt):
            i, j = int(k // n), int(k % n)
            adj.setdefault(i, {})[j] = int(c)
            adj.setdefault(j, {})[i] = int(c)
    return adj


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def smooth(transforms: np.ndarray, window: int = 3) -> np.ndarray:
    """Centered moving average whose window shrinks at the ends (no end-point lag)."""
    T = len(transforms)
    k = window // 2
    if k == 0 or T < 3:
        return transforms
    out = transforms.copy()
    for t in range(1, T):
        r = min(k, t, T - 1 - t)
        out[t] = transforms[t - r:t + r + 1].mean(0)
    out[0] = IDENTITY  # frame 0 is the reference by construction
    return out


def to_similarity(M: np.ndarray) -> np.ndarray:
    """Closest similarity (least squares) to a 2x3 affine."""
    a = (M[0, 0] + M[1, 1]) / 2
    b = (M[1, 0] - M[0, 1]) / 2
    return np.array([[a, -b, M[0, 2]], [b, a, M[1, 2]]], np.float64)


def _photo_err(tmpl: np.ndarray, frame: np.ndarray, mask: np.ndarray, M: np.ndarray) -> float:
    """Mean absolute difference between the template region and frame warped back by M."""
    h, w = tmpl.shape[:2]
    back = cv2.warpAffine(frame.astype(np.float32), M.astype(np.float32), (w, h),
                          flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    sel = mask > 0
    return float(np.abs(back[sel] - tmpl[sel]).mean())


class _ECC:
    """Photometric refinement of a group's transform against its frame-0 look.

    The mask is slightly dilated so the group's silhouette edges are included:
    flat vector art has almost no interior texture, edges carry the signal.
    A refined estimate is kept only if it lowers the photometric error.
    """

    def __init__(self, gray0: np.ndarray, mask: np.ndarray, iterations: int = 50):
        self.tmpl = gray0.astype(np.float32)
        self.m = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        self.ok = self.m.sum() >= 50
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-4)
        ys, xs = np.nonzero(mask)
        self.probe = np.stack([xs, ys], 1)[:: max(1, len(xs) // 200)].astype(np.float64) if len(xs) else None
        self.guard = max(6.0, 0.35 * float(np.sqrt(mask.sum()))) if len(xs) else 6.0

    def refine(self, frame: np.ndarray, M: np.ndarray) -> np.ndarray:
        if not self.ok:
            return M
        warp = M.astype(np.float32).copy()
        frame32 = frame.astype(np.float32)
        try:
            if hasattr(cv2, "findTransformECCWithMask"):  # OpenCV >= 4.12: true template mask
                _, warp = cv2.findTransformECCWithMask(self.tmpl, frame32, self.m, np.ones_like(self.m), warp,
                                                       cv2.MOTION_AFFINE, self.crit, 3)
            else:  # older OpenCV only masks the input image: move the mask into frame t first
                h, w = frame.shape[:2]
                im = cv2.warpAffine(self.m, warp, (w, h), flags=cv2.INTER_NEAREST)
                _, warp = cv2.findTransformECC(self.tmpl, frame32, warp, cv2.MOTION_AFFINE, self.crit, im, 3)
        except cv2.error:
            return M
        cand = to_similarity(warp.astype(np.float64))
        if np.max(np.linalg.norm(apply(cand, self.probe) - apply(M, self.probe), axis=1)) >= self.guard:
            return M
        if _photo_err(self.tmpl, frame, self.m, cand) < _photo_err(self.tmpl, frame, self.m, M):
            return cand
        return M


def estimate_motion(ids: np.ndarray, n: int, traj: np.ndarray, valid: np.ndarray, owner: np.ndarray,
                    merge_px: float = 1.5, static_px: float = 0.75, min_points: int = 6,
                    smooth_window: int = 3, flows=None, step_fn=None, region_points: int = 600,
                    seed: int = 0, grays: Optional[Sequence[np.ndarray]] = None) -> MotionResult:
    """Group elements that move together and fit one transform per group.

    1. fit a similarity track per element (elements with < ``min_points``
       tracked points are "weak" and later inherit a neighbour's group);
    2. merge adjacent elements whose tracks agree within ``merge_px`` pixels
       (mean over time, evaluated at the pair's mid-point);
    3. refit one track per group: re-seeded incremental tracking over all of
       the group's frame-0 pixels when ``flows`` are given, else long tracks;
    4. groups whose mean motion is below ``static_px`` become static (-1).
    """
    T = traj.shape[0]
    npts = np.bincount(owner, minlength=n)[:n]
    centroid = np.zeros((n, 2))
    elem_tr: Dict[int, np.ndarray] = {}
    for e in range(n):
        sel = owner == e
        if npts[e] == 0:
            continue
        centroid[e] = traj[0, sel].mean(0)
        if npts[e] >= min_points:
            elem_tr[e] = fit_track(traj, valid, sel)

    adj = adjacency(ids, n)
    uf = _UF(n)
    strong = sorted(elem_tr)
    for i in strong:
        for j in adj.get(i, {}):
            if j <= i or j not in elem_tr:
                continue
            mid = (centroid[i] + centroid[j]) / 2
            d = np.mean([np.linalg.norm(apply(elem_tr[i][t], mid) - apply(elem_tr[j][t], mid))
                         for t in range(1, T)]) if T > 1 else 0.0
            if d < merge_px:
                uf.union(i, j)

    # weak / tiny elements join the neighbour they share the longest border with
    for e in range(n):
        if e in elem_tr or npts[e] == 0:
            continue
        nb = adj.get(e, {})
        strong_nb = {j: c for j, c in nb.items() if j in elem_tr}
        if strong_nb:
            uf.union(e, max(strong_nb, key=strong_nb.get))

    roots = np.array([uf.find(e) for e in range(n)])
    group_of = np.full(n, -1, int)
    transforms: Dict[int, np.ndarray] = {}
    gid = 0
    for r in np.unique(roots):
        members = np.nonzero(roots == r)[0]
        members = members[npts[members] > 0]
        if len(members) == 0:
            continue
        sel = np.isin(owner, members)
        if sel.sum() == 0:
            continue
        if flows is not None and step_fn is not None:
            ys, xs = np.nonzero(np.isin(ids, members))
            pts = np.stack([xs, ys], 1).astype(np.float64) + 0.5
            if len(pts) > region_points:
                pts = pts[np.random.default_rng(seed).choice(len(pts), region_points, replace=False)]
            tr = refit_incremental(flows, pts, T, step_fn, grays, np.isin(ids, members) if grays is not None else None)
            tr = smooth(tr, smooth_window)
        else:
            tr = smooth(fit_track(traj, valid, sel), smooth_window)
        c = traj[0, sel].mean(0)
        motion = np.mean([np.linalg.norm(apply(tr[t], c) - c) for t in range(T)]) if T > 1 else 0.0
        if motion < static_px:
            continue
        group_of[members] = gid
        transforms[gid] = tr
        gid += 1
    return MotionResult(group_of=group_of, transforms=transforms, n_points=npts)
