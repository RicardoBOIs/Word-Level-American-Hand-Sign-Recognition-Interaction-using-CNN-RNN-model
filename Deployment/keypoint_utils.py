# keypoint_utils.py
# ------------------------------------------------------------
# Build 54 landmarks from MediaPipe Holistic results:
#   12 upper-body (shoulders/elbows/wrists + pinky/index/thumb tips)
# + 21 left hand + 21 right hand  → (54,4)
# 64-frame ring buffer + temporal reconstruction + EMA smoothing
# + consistent normalization across the window.
# ------------------------------------------------------------
import numpy as np, time, collections
from typing import Tuple

def build_54_from_holistic(res) -> np.ndarray:
    """
    Returns (54,4): x,y,z,visibility
    12 upper-body: L/R shoulders, elbows, wrists + L/R pinky/index/thumb tips
    Then LH 21, RH 21. Missing parts return zeros.
    """
    try:
        import mediapipe as mp
        P = mp.solutions.holistic.PoseLandmark
    except Exception:
        P = None

    UB_IDS = [
        getattr(P, "LEFT_SHOULDER", 11),
        getattr(P, "RIGHT_SHOULDER", 12),
        getattr(P, "LEFT_ELBOW", 13),
        getattr(P, "RIGHT_ELBOW", 14),
        getattr(P, "LEFT_WRIST", 15),
        getattr(P, "RIGHT_WRIST", 16),
        getattr(P, "LEFT_PINKY", 17),
        getattr(P, "RIGHT_PINKY", 18),
        getattr(P, "LEFT_INDEX", 19),
        getattr(P, "RIGHT_INDEX", 20),
        getattr(P, "LEFT_THUMB", 21),
        getattr(P, "RIGHT_THUMB", 22),
    ]

    def _pose12():
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            arr = np.array([[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility] for i in UB_IDS],
                           dtype=np.float32)
        else:
            arr = np.zeros((12, 4), np.float32)
        return arr
    
    def _hand21(hand):
        if hand:
            lms = hand.landmark
            w = np.array([lms[0].x, lms[0].y], dtype=np.float32)  # wrist (idx 0)
            arr = []
            for i, lm in enumerate(lms):
                if i == 0:
                    conf = 1.0
                else:
                    d = np.linalg.norm(np.array([lm.x, lm.y], dtype=np.float32) - w)
                    conf = max(0.1, 1.0 - 2.0 * d)  # same rule as training
                arr.append([lm.x, lm.y, lm.z, conf])
            return np.array(arr, dtype=np.float32)
        return np.zeros((21, 4), np.float32)


class PoseBuffer54:
    def __init__(self, T=64):
        self.T = T
        self.buf  = np.zeros((T, 54, 4), np.float32)
        self.mask = np.zeros((T, 54),    np.bool_)
        self.idx = 0
        self.filled = 0

    def push(self, frame_54x4):
        j = self.idx % self.T
        self.buf[j]  = frame_54x4
        self.mask[j] = ~(frame_54x4[:, :3] == 0).all(-1)
        self.idx += 1
        self.filled = min(self.filled + 1, self.T)

    def get_window(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.filled < self.T:
            return self.buf[:self.filled], self.mask[:self.filled]
        k = self.idx % self.T
        return (np.concatenate([self.buf[k:],  self.buf[:k]],  0),
                np.concatenate([self.mask[k:], self.mask[:k]], 0))

    def get_window_copy(self) -> np.ndarray:
        w, _ = self.get_window()
        return w.copy()

def temporal_reconstruct_linear(window: np.ndarray) -> np.ndarray:
    """
    Fill missing joints across time via linear interpolation (x,y,z only).
    Leaves visibility untouched.
    """
    x = window.copy()
    T, K, _ = x.shape
    idx = np.arange(T)
    miss = (x[:, :, :3] == 0).all(-1)  # (T,K)

    for j in range(K):
        m = ~miss[:, j]
        if not m.any():
            continue
        for c in range(3):
            v = x[:, j, c]
            if (~m).any():
                v[~m] = np.interp(idx[~m], idx[m], v[m])
            x[:, j, c] = v
    return x

def smooth_ema(window: np.ndarray, base_alpha: float = 0.25, min_alpha: float = 0.05) -> np.ndarray:
    """
    Confidence-weighted EMA per joint/channel.
    Larger confidence -> larger alpha (less smoothing).
    """
    x = window.copy()
    T, K, _ = x.shape
    conf = np.clip(x[:, :, 3], 0.0, 1.0)  # (T,K)
    for j in range(K):
        for c in range(3):  # smooth x,y,z only
            ema = x[0, j, c]
            for t in range(1, T):
                a = min_alpha + (base_alpha - min_alpha) * conf[t, j]
                ema = a * x[t, j, c] + (1.0 - a) * ema
                x[t, j, c] = ema
    return x
"""
def normalize_window_consistent(window: np.ndarray) -> np.ndarray:
   
    x = window.copy()
    shoulders = x[:, [0, 1], :2]             # L/R shoulders at indices 0/1
    center = shoulders.mean(1, keepdims=True)
    x[:, :, :2] -= center
    d = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1)
    d = d[np.isfinite(d) & (d > 1e-6)]
    s = np.median(d) if d.size else 1.0
    x[:, :, :2] /= (s if s > 1e-6 else 1.0)
    return x
"""

def normalize_window_consistent(window: np.ndarray, NOSE_SCALE_RATIO: float = 0.50) -> np.ndarray:
    """
    Neck-center; scale all (x,y,z) by approx nose–neck = shoulder_dist * NOSE_SCALE_RATIO;
    then make each hand wrist-relative (x,y,z).
    """
    x = window.copy()
    T, K, C = x.shape

    # indices
    POSE_N, HAND_N = 12, 21
    LH = POSE_N          # 12
    RH = POSE_N + HAND_N # 33

    # 1) neck center (mean of L/R shoulders at indices 0/1)
    shoulders = x[:, [0, 1], :3]           # use x,y,z
    neck = shoulders.mean(1, keepdims=True)
    x[:, :, :3] -= neck

    # 2) scale by (shoulder distance * NOSE_SCALE_RATIO), median over the clip
    sh_xy = shoulders[:, :, :2]
    d_sh = np.linalg.norm(sh_xy[:, 0] - sh_xy[:, 1], axis=-1)
    d_sh = d_sh[np.isfinite(d_sh) & (d_sh > 1e-6)]
    s = (np.median(d_sh) if d_sh.size else 1.0) * float(NOSE_SCALE_RATIO)
    if not np.isfinite(s) or s <= 1e-6:
        s = 1.0
    x[:, :, :3] /= s

    # 3) hands wrist-relative (x,y,z)
    if np.isfinite(x[:, LH, :3]).any():
        lw = x[:, LH, :3].copy()
        x[:, LH:LH+HAND_N, :3] -= lw[:, None, :]
    if np.isfinite(x[:, RH, :3]).any():
        rw = x[:, RH, :3].copy()
        x[:, RH:RH+HAND_N, :3] -= rw[:, None, :]

    return x




def logits_ema_update(ema_logits, logits, alpha=0.4):
    if ema_logits is None:
        return logits.detach()
    return alpha * logits + (1 - alpha) * ema_logits
