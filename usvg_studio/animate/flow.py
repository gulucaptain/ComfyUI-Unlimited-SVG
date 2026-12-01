"""Video loading, alignment to the source image, and dense point tracking."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


def load_video(path: str, max_frames: Optional[int] = None) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded from {path}")
    return frames, float(fps)


def to_rgb_array(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.array(img.convert("RGB"))
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return arr[..., :3]


def resize_frames(frames: Sequence[np.ndarray], size: Tuple[int, int]) -> List[np.ndarray]:
    w, h = size
    return [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]


def align_to_reference(frames: List[np.ndarray], reference: np.ndarray, iterations: int = 200) -> List[np.ndarray]:
    """Warp all frames by the affine that best maps frame 0 onto ``reference``.

    Image-to-video models often shift/zoom the first frame slightly; this undoes
    that global offset so SVG coordinates line up with the video.
    """
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(gr, g0, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5),
                                       None, 5)
    except cv2.error:
        return frames  # keep unaligned if ECC fails
    h, w = reference.shape[:2]
    return [cv2.warpAffine(f, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE) for f in frames]


def _sample(flow: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample an HxWx2 flow field at float points (N,2) in (x, y)."""
    h, w = flow.shape[:2]
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = (x - x0)[:, None], (y - y0)[:, None]
    f00, f10 = flow[y0, x0], flow[y0, x0 + 1]
    f01, f11 = flow[y0 + 1, x0], flow[y0 + 1, x0 + 1]
    return (f00 * (1 - dx) * (1 - dy) + f10 * dx * (1 - dy) + f01 * (1 - dx) * dy + f11 * dx * dy)


def compute_flows(frames: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Forward/backward DIS optical flow between consecutive frames."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    return [(dis.calc(grays[t - 1], grays[t], None), dis.calc(grays[t], grays[t - 1], None))
            for t in range(1, len(grays))]


def step(flows, t: int, p: np.ndarray, fb_thresh: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Move points ``p`` from frame t-1 to frame t; returns new points and a validity mask."""
    fwd, bwd = flows[t - 1]
    h, w = fwd.shape[:2]
    q = p + _sample(fwd, p)
    back = q + _sample(bwd, q)
    ok = np.linalg.norm(back - p, axis=1) < fb_thresh
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    return q, ok & inside


def track_points(frames: Sequence[np.ndarray], seeds: np.ndarray, fb_thresh: float = 1.0, flows=None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Advect ``seeds`` (N,2) through dense DIS optical flow.

    Returns trajectories (T,N,2) and validity (T,N). A point becomes invalid once
    it fails a forward-backward consistency check or leaves the frame.
    """
    flows = flows if flows is not None else compute_flows(frames)
    T, N = len(frames), len(seeds)
    traj = np.zeros((T, N, 2), np.float32)
    valid = np.zeros((T, N), bool)
    traj[0], valid[0] = seeds, True
    for t in range(1, T):
        q, ok = step(flows, t, traj[t - 1], fb_thresh)
        traj[t] = q
        valid[t] = valid[t - 1] & ok
    return traj, valid
