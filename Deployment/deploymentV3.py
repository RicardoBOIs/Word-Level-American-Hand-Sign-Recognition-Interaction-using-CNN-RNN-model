from __future__ import annotations
import os, sys, time, threading, tempfile
from collections import OrderedDict, deque, defaultdict
from typing import Dict, Any, Iterable

# Silence MediaPipe's verbose logging
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
import torch
from torchvision import transforms
from PySide6 import QtCore, QtWidgets, QtGui
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw

# ── project imports ────────────────────────────────────────────────────
from custom_models_MultiModal import I3DFeatureExtractor
try:
    from custom_models_MultiModal import ImprovedSignLanguageModel as TwoStreamModel
except Exception:
    from custom_models_MultiModal import SignLanguageI3D_LSTM as TwoStreamModel

from pytorch_i3d import InceptionI3d
from helper_label import load_labels_auto

from keypoint_utils import (
    build_54_from_holistic, PoseBuffer54,
    temporal_reconstruct_linear, smooth_ema, normalize_window_consistent,
    logits_ema_update,
)
from gemini_client import GeminiClient

# ── basic config ───────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_MIXED_FP16 = DEVICE == "cuda"
USE_SKELETON = True # use MediaPipe Holistic for pose estimation
SEQ_LEN = 64
VIDEO_SIZE = (224, 224)
CAM_W, CAM_H = 640, 480
CONF_EMA_ALPHA = 0.4

# Record-first flow config
COUNTDOWN_SEC = 3.0
SEGMENT_SEC   = 3
SEGMENT_FPS   = 25

# Gemini
GEMINI_MODEL  = "gemini-1.5-flash" # Updated model name
GEMINI_TIMEOUT = 20.0  # seconds

# --- DTW Configuration ---
DTW_DISTANCE_THRESHOLD = 0.4 # Used to convert DTW distance to a confidence score
DTW_WEIGHT = 0.3 # How much influence DTW has on the final score (DL weight is 1.0 - DTW_WEIGHT)
DTW_LIBRARY_PATH = "C:/Users/John/Desktop/dtw_reference_library_v2/dtw_reference_library_v2"

# ── model catalog (edit absolute paths if needed) ──────────────────────
MODEL_CATALOG = {
    "Law_Government":  {
        "ckpt":   "C:/Users/John/Desktop/Model/New_Model/law_gouvernment.pth",
        "labels": "D:/Downloads/law_government.wlasl.json",
    },
    "Medical Clinic":   {
        "ckpt":   "C:/Users/John/Desktop/Model/New_Model/medical_clinic.pth",
        "labels": "D:/Downloads/medical_clinic_hospital.wlasl.json",
    },
    "Ofiice Work":      {
        "ckpt":   "C:/Users/John/Desktop/Model/New_Model/office_work.pth",
        "labels": "D:/Downloads/office_work_business.wlasl.json",
    },
    "Travel Transport":  {
        "ckpt":   "C:/Users/John/Desktop/Model/New_Model/travel_transport.pth",
        "labels": "D:/Downloads/travel_transport.wlasl.json",
    },
    "Cafe/Restaurant":  {
        "ckpt":   "C:/Users/John/Desktop/Model/New_Model/restaurant_cafe.pth",
        "labels": "D:/Downloads/restaurant_cafe.wlasl.json",
    },
}
DEFAULT_MODEL_NAME = "Law_Government"

# --- Landmark Indices and Feature Extraction for DTW ---
L_SHOULDER, R_SHOULDER = 0, 1
L_WRIST, R_WRIST = 4, 5
LH_WRIST = 12
LH_THUMB_TIP, LH_INDEX_TIP, LH_MIDDLE_TIP, LH_RING_TIP, LH_PINKY_TIP = 16, 20, 24, 28, 32
RH_WRIST = 33
RH_THUMB_TIP, RH_INDEX_TIP, RH_MIDDLE_TIP, RH_RING_TIP, RH_PINKY_TIP = 37, 41, 45, 49, 53

def extract_feature_sequence(pose_sequence: np.ndarray) -> np.ndarray:
    num_frames = pose_sequence.shape[0]
    feature_sequences = []
    for i in range(num_frames):
        frame_landmarks = pose_sequence[i]
        left_shoulder = frame_landmarks[L_SHOULDER, :2]
        right_shoulder = frame_landmarks[R_SHOULDER, :2]
        shoulder_midpoint = (left_shoulder + right_shoulder) / 2
        shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
        if shoulder_dist < 1e-6: shoulder_dist = 1.0

        left_wrist_pos = (frame_landmarks[L_WRIST, :2] - shoulder_midpoint) / shoulder_dist
        right_wrist_pos = (frame_landmarks[R_WRIST, :2] - shoulder_midpoint) / shoulder_dist
        
        lh_wrist = frame_landmarks[LH_WRIST, :2]
        rh_wrist = frame_landmarks[RH_WRIST, :2]
        
        lh_features = np.array([np.linalg.norm(frame_landmarks[p, :2] - lh_wrist) for p in [LH_THUMB_TIP, LH_INDEX_TIP, LH_MIDDLE_TIP, LH_RING_TIP, LH_PINKY_TIP]]) / shoulder_dist
        rh_features = np.array([np.linalg.norm(frame_landmarks[p, :2] - rh_wrist) for p in [RH_THUMB_TIP, RH_INDEX_TIP, RH_MIDDLE_TIP, RH_RING_TIP, RH_PINKY_TIP]]) / shoulder_dist
        
        feature_vector = np.concatenate([left_wrist_pos, right_wrist_pos, lh_features, rh_features])
        feature_sequences.append(feature_vector)
    return np.array(feature_sequences, dtype=np.float32)

# --- DTW Manager Class ---
class DTWManager:
    def __init__(self, radius: int = 2, normalize_by_path: bool = True, use_min_instead_of_mean: bool = True):
        self.reference_library = defaultdict(list)
        self.is_loaded = False
        self.radius = radius
        self.normalize_by_path = normalize_by_path
        self.use_min_instead_of_mean = use_min_instead_of_mean
        self.label_stats = {}   # per-label calibration
        self.global_scale = 1.0 # fallback

    def load_library(self, library_path: str):
        self.reference_library.clear()
        self.label_stats.clear()
        self.is_loaded = False
        if not os.path.isdir(library_path):
            print(f"Warning: DTW library path not found: {library_path}")
            return

        print(f"Loading DTW reference library from: {library_path}")
        total_refs = 0
        for sign_label in os.listdir(library_path):
            sign_dir = os.path.join(library_path, sign_label)
            if os.path.isdir(sign_dir):
                for fname in os.listdir(sign_dir):
                    if fname.endswith('.npy'):
                        fpath = os.path.join(sign_dir, fname)
                        arr = np.load(fpath)
                        # sanity: ensure 2D [T, F]
                        if arr.ndim == 1:
                            arr = arr.reshape(-1, arr.shape[-1])
                        self.reference_library[sign_label].append(arr.astype(np.float32))
                        total_refs += 1

        if not self.reference_library:
            print("Warning: DTW library was empty.")
            return

        self._calibrate()
        self.is_loaded = True
        print(f"DTW library loaded with {len(self.reference_library)} signs / {total_refs} refs.")

    def _pairwise_dist(self, a: np.ndarray, b: np.ndarray) -> float:
        from fastdtw import fastdtw
        dist, path = fastdtw(a, b, radius=self.radius, dist=euclidean)
        if self.normalize_by_path:
            dist = dist / max(1, len(path))
        return float(dist)

    def _calibrate(self):
        # Estimate typical intra-class distance scale per label and global scale as fallback
        intra_means = []
        for label, refs in self.reference_library.items():
            vals = []
            if len(refs) >= 2:
                for i in range(len(refs)):
                    for j in range(i+1, len(refs)):
                        vals.append(self._pairwise_dist(refs[i], refs[j]))
            # If only one ref, we can't compute pairs; leave empty
            if vals:
                self.label_stats[label] = {
                    "intra_mean": float(np.mean(vals)),
                    "intra_med":  float(np.median(vals)),
                    "intra_p25":  float(np.percentile(vals, 25)),
                    "intra_p75":  float(np.percentile(vals, 75)),
                }
                intra_means.extend(vals)

        self.global_scale = float(np.median(intra_means)) if intra_means else 50.0  # robust fallback
        print(f"[DTW] Global scale ~ median intra-class distance = {self.global_scale:.3f}")

    def get_distance_for_label(self, live_feature_sequence: np.ndarray, label: str) -> float:
        if not self.is_loaded or label not in self.reference_library:
            return float('inf')
        dists = [self._pairwise_dist(live_feature_sequence, ref) for ref in self.reference_library[label]]
        if not dists:
            return float('inf')
        return min(dists) if self.use_min_instead_of_mean else float(np.mean(dists))

    def score_for_label(self, live_feature_sequence: np.ndarray, label: str) -> float:
        """Map DTW distance to [0,1] using an adaptive scale."""
        dist = self.get_distance_for_label(live_feature_sequence, label)
        if not np.isfinite(dist):
            return 0.0
        # choose scale: per-label if available else global
        scale = self.label_stats.get(label, {}).get("intra_med", self.global_scale)
        
        scale = max(scale, 1e-6)
        # Smooth decay (well-behaved across big ranges)
        # score = exp(-dist/scale)
        score = float(np.exp(-dist/scale))
        return float(np.clip(score, 0.0, 1.0))

# (Helper functions remain the same)
def _build_id_maps_from_catalog_labels(labels_field):
    if isinstance(labels_field, (list, tuple)):
        id2label = {i: str(name) for i, name in enumerate(labels_field)}
        return id2label, {v: k for k, v in id2label.items()}
    if isinstance(labels_field, dict):
        id2label = {int(k): str(v) for k, v in labels_field.items()}
        id2label = dict(sorted(id2label.items()))
        return id2label, {v: k for k, v in id2label.items()}
    if isinstance(labels_field, str) and labels_field.strip():
        id2label, label2id = load_labels_auto(labels_field)
        return id2label, label2id
    return {}, {}

_to_tensor = transforms.ToTensor()
_video_tf = transforms.Compose([
    transforms.Resize(VIDEO_SIZE, antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
def preprocess_frame_for_i3d(arr_rgb_u8: np.ndarray) -> torch.Tensor:
    return _video_tf(_to_tensor(arr_rgb_u8))

def _pick_state_dict(obj: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    for k in ("state_dict_ema", "state_dict", "model", "model_state_dict", "net", "weights"):
        if isinstance(obj, dict) and k in obj and isinstance(obj[k], dict):
            return obj[k]
    if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj
    raise ValueError("No state_dict found in checkpoint")

def _strip_prefix(sd: Dict[str, torch.Tensor], prefixes: Iterable[str]) -> Dict[str, torch.Tensor]:
    new = OrderedDict()
    for k, v in sd.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        new[nk] = v
    return new

def load_weights_flex(model: torch.nn.Module, ckpt_path: str, device: torch.device, *, strip_common_prefixes=True, strict=False):
    sd = torch.load(ckpt_path, map_location="cpu")
    sd = _pick_state_dict(sd) if isinstance(sd, dict) else sd
    if strip_common_prefixes:
        sd = _strip_prefix(sd, ("module.", "model.", "net.", "backbone."))
    miss, unexp = model.load_state_dict(sd, strict=strict)
    model.to(device)
    return miss, unexp

class ModelManager(QtCore.QObject):
    loaded = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.model = None
        self.id2label: dict[int, str] = {}
        self.name = ""

    def load(self, name: str):
        spec = MODEL_CATALOG.get(name)
        if not spec:
            self.failed.emit(f"Unknown model key '{name}'"); return
        ckpt = spec.get("ckpt", "")
        if not os.path.isfile(ckpt):
            self.failed.emit("Checkpoint missing"); return
        id2label, label2id = _build_id_maps_from_catalog_labels(spec.get("labels"))
        if not id2label:
            self.failed.emit("Labels not found/parsed. Check the labels path.")
            return
        num_classes = len(id2label)
        model = self._build_model(num_classes)
        try:
            load_weights_flex(model, ckpt, torch.device(DEVICE), strict=True)
            model.eval()
        except Exception as e:
            self.failed.emit(f"load_state_dict failed: {e}"); return
        with self._lock:
            self.model = model
            self.id2label = id2label
            self.name = name
        self.loaded.emit(name)

    def _build_model(self, num_classes: int) -> torch.nn.Module:
        i3d = InceptionI3d(2000, in_channels=3)
        feat = I3DFeatureExtractor(i3d)
        try:
            return TwoStreamModel(i3d_feature_extractor=feat, num_classes=num_classes, pose_feature_dim=512, video_feature_dim=1024)
        except TypeError:
            return TwoStreamModel(feat, num_joints=54, num_classes=num_classes)

    def get(self):
        with self._lock:
            return self.model, self.id2label, self.name

class CameraRecorder(QtCore.QThread):
    frame_signal = QtCore.Signal(np.ndarray)
    done_signal  = QtCore.Signal(str)
    alert_signal = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.stop_evt = threading.Event()
        self.temp_path = ""

    def stop(self):
        self.stop_evt.set()

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.alert_signal.emit("Camera cannot open"); return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        countdown_start = time.time()
        while time.time() - countdown_start < COUNTDOWN_SEC:
            if self.stop_evt.is_set(): cap.release(); return
            ok, frame = cap.read()
            if not ok: time.sleep(0.02); continue
            remaining = COUNTDOWN_SEC - (time.time() - countdown_start)
            text = f"{int(np.ceil(remaining))}"
            h, w = frame.shape[:2]
            font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, min(w,h)/150, max(3,int(min(w,h)/150 * 3))
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            x, y = (w - tw)//2, (h + th)//2
            cv2.putText(frame, text, (x, y), font, scale, (0,0,0), thick+4, cv2.LINE_AA)
            cv2.putText(frame, text, (x, y), font, scale, (255,255,255), thick, cv2.LINE_AA)
            self.frame_signal.emit(frame)
            time.sleep(1 / SEGMENT_FPS)
        self.temp_path = os.path.join(tempfile.gettempdir(), f"signbridge_clip_{int(time.time())}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.temp_path, fourcc, SEGMENT_FPS, (CAM_W, CAM_H))
        record_start = time.time()
        while time.time() - record_start < SEGMENT_SEC:
            if self.stop_evt.is_set():
                writer.release(); cap.release(); return
            ok, frame = cap.read()
            if not ok: continue
            cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
            writer.write(frame)
            self.frame_signal.emit(frame)
            time.sleep(1 / SEGMENT_FPS)
        writer.release()
        cap.release()
        if not self.stop_evt.is_set():
            self.done_signal.emit(self.temp_path)

class VideoFileWorker(QtCore.QThread):
    word_signal  = QtCore.Signal(str, float, list) 
    frame_signal  = QtCore.Signal(np.ndarray)
    stat_signal   = QtCore.Signal(str)
    alert_signal  = QtCore.Signal(str)
    done_signal   = QtCore.Signal(list, str)

    def __init__(self, manager: ModelManager, dtw_manager: DTWManager, video_path: str, window=SEQ_LEN, stride=16):
        super().__init__()
        self.mgr = manager
        self.dtw_mgr = dtw_manager
        self.video_path = video_path
        self.window = int(window)
        self.stride = int(stride)
        self.stop_evt = threading.Event()
        
        self.total_predictions = 0
        self.fused_overrides = 0

    def stop(self):
        self.stop_evt.set()

    def run(self):
        if not os.path.isfile(self.video_path):
            self.alert_signal.emit("Video not found"); return
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.alert_signal.emit("Cannot open video"); return
        fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        holo = None
        if USE_SKELETON:
            import mediapipe as mp
            mp_holo = mp.solutions.holistic
            self._mp_draw, self._mp_style = mp.solutions.drawing_utils, mp.solutions.drawing_styles
            self._mp_holo = mp_holo
            holo = mp_holo.Holistic(static_image_mode=False, model_complexity=1,
                                    enable_segmentation=False, smooth_landmarks=True,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
        pose_buf, vid_buf, ema_logits, segments = PoseBuffer54(T=self.window), [], None, []
        idx = 0
        try:
            self.stat_signal.emit(f"Analyzing… {total} frames @ {fps:.1f} fps")
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok: break
                idx += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                pose54 = None
                if USE_SKELETON and holo:
                    res = holo.process(rgb)
                    if res.pose_landmarks: self._mp_draw.draw_landmarks(frame, res.pose_landmarks, self._mp_holo.POSE_CONNECTIONS)
                    if res.left_hand_landmarks: self._mp_draw.draw_landmarks(frame, res.left_hand_landmarks, self._mp_holo.HAND_CONNECTIONS)
                    if res.right_hand_landmarks: self._mp_draw.draw_landmarks(frame, res.right_hand_landmarks, self._mp_holo.HAND_CONNECTIONS)
                    pose54 = build_54_from_holistic(res)
                
                if pose54 is None:
                    pose54 = np.zeros((54, 4), np.float32)
                
                pose_buf.push(np.nan_to_num(pose54, nan=0.0))
                vid_buf.append(preprocess_frame_for_i3d(rgb))
                if len(vid_buf) > self.window: vid_buf.pop(0)
                self.frame_signal.emit(frame)
                
                if pose_buf.filled >= self.window and ((idx - self.window) % self.stride) == 0:
                    self.total_predictions += 1
                    pose_window_raw = pose_buf.get_window_copy()
                    
                    # Normalize for the DL model
                    win_normalized = normalize_window_consistent(smooth_ema(temporal_reconstruct_linear(pose_window_raw)))
                    
                    # --- CORRECTED: Extract DTW features from the *normalized* data ---
                    live_features = extract_feature_sequence(win_normalized)
                    
                    video_t = torch.stack(vid_buf, dim=1).unsqueeze(0).to(DEVICE)
                    pose_t = torch.from_numpy(win_normalized).unsqueeze(0).to(DEVICE)
                    if USE_MIXED_FP16: video_t, pose_t = video_t.half(), pose_t.half()
                    
                    model, id2label, _ = self.mgr.get()
                    if not model: self.alert_signal.emit("Model not loaded"); break

                    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=USE_MIXED_FP16):
                        out = model(video_t, pose_t)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    logits = logits.squeeze(0)
                    ema_logits = logits_ema_update(ema_logits, logits, alpha=CONF_EMA_ALPHA)
                    probs = torch.softmax(ema_logits, dim=-1)
                    
                    fused_scores = {}
                    top_dl_probs, top_dl_indices = torch.topk(probs, k=min(5, len(probs)))

                    print("\n--- Prediction Analysis ---")
                    
                    for i in range(top_dl_indices.numel()):
                        label_idx = top_dl_indices[i].item()
                        label = id2label[label_idx]
                        dl_prob = top_dl_probs[i].item()
                        
                        dtw_dist = self.dtw_mgr.get_distance_for_label(live_features, label)
                        dtw_score = self.dtw_mgr.score_for_label(live_features, label)
                        
                        fused_score = ((1.0 - DTW_WEIGHT) * dl_prob) + (DTW_WEIGHT * dtw_score)
                        fused_scores[label] = fused_score
                        
                        print(f"  - {label:<15} | DL: {dl_prob:.2f}, DTW: {dtw_score:.2f} (Dist: {dtw_dist:.2f}), Fused: {fused_score:.2f}")

                    final_word = max(fused_scores, key=fused_scores.get)
                    dl_word = id2label[top_dl_indices[0].item()]
                    
                    if final_word != dl_word:
                        self.fused_overrides += 1
                        print(f"-> Fused result '{final_word}' overrides DL result '{dl_word}'")
                    else:
                        print(f"-> Fused result '{final_word}' confirms DL result.")

                    final_conf = probs[top_dl_indices[0]].item()
                    topk_list_for_ui = [(label, probs[idx].item()) for label, idx in zip(
                        [id2label[i.item()] for i in top_dl_indices], top_dl_indices)]

                    self.word_signal.emit(final_word, final_conf, topk_list_for_ui)
                    segments.append(( (idx - self.window + 1) / fps, idx / fps, final_word, final_conf ))

                if idx % max(1, int(fps)) == 0: self.stat_signal.emit(f"Processing… {idx}/{total}")
        finally:
            if holo: holo.close()
            cap.release()
            
            if self.total_predictions > 0:
                override_percent = (self.fused_overrides / self.total_predictions) * 100
                print("\n--- Final DTW Fusion Stats ---")
                print(f"Total Predictions: {self.total_predictions}")
                print(f"Fused logic overrode DL prediction: {self.fused_overrides} times ({override_percent:.1f}%)")
                print("------------------------------\n")

        if 0 < pose_buf.filled < self.window and 0 < len(vid_buf) < self.window:
            self.total_predictions += 1
            Tcur = len(vid_buf)
            
            pad_v = [vid_buf[-1].clone() for _ in range(self.window - Tcur)]
            video_t = torch.stack(vid_buf + pad_v, dim=1).unsqueeze(0).to(DEVICE)
            
            win_raw = pose_buf.get_window_copy()
            pad_p = np.repeat(win_raw[-1:, :, :], self.window - win_raw.shape[0], axis=0)
            win_padded_raw = np.concatenate([win_raw, pad_p], axis=0)

            win_processed = temporal_reconstruct_linear(win_padded_raw)
            win_processed = smooth_ema(win_processed, base_alpha=0.25, min_alpha=0.05)
            win_processed = normalize_window_consistent(win_processed)
            
            # --- CORRECTED: Extract DTW features from the *normalized* data ---
            live_features = extract_feature_sequence(win_processed)
            
            pose_t = torch.from_numpy(win_processed).unsqueeze(0).to(DEVICE)

            if USE_MIXED_FP16:
                video_t, pose_t = video_t.half(), pose_t.half()

            model, id2label, _ = self.mgr.get()
            if model is not None:
                with torch.inference_mode(), torch.amp.autocast('cuda', enabled=USE_MIXED_FP16):
                    out = model(video_t, pose_t)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                probs = torch.softmax(logits.squeeze(0), dim=-1)
                
                fused_scores = {}
                top_dl_probs, top_dl_indices = torch.topk(probs, k=min(5, len(probs)))

                print("\n--- Prediction Analysis (Short Clip) ---")

                for i in range(top_dl_indices.numel()):
                    label_idx = top_dl_indices[i].item()
                    label = id2label[label_idx]
                    dl_prob = top_dl_probs[i].item()
                    
                    dtw_dist = self.dtw_mgr.get_distance_for_label(live_features, label)
                    dtw_score = self.dtw_mgr.score_for_label(live_features, label)
                    
                    fused_score = ((1.0 - DTW_WEIGHT) * dl_prob) + (DTW_WEIGHT * dtw_score)
                    fused_scores[label] = fused_score
                    
                    print(f"  - {label:<15} | DL: {dl_prob:.2f}, DTW: {dtw_score:.2f} (Dist: {dtw_dist:.2f}), Fused: {fused_score:.2f}")

                final_word = max(fused_scores, key=fused_scores.get)
                dl_word = id2label[top_dl_indices[0].item()]

                if final_word != dl_word:
                    self.fused_overrides += 1
                    print(f"-> Fused result '{final_word}' overrides DL result '{dl_word}'")
                else:
                    print(f"-> Fused result '{final_word}' confirms DL result.")

                final_conf = probs[top_dl_indices[0]].item()
                topk_list_for_ui = [(label, probs[idx].item()) for label, idx in zip(
                    [id2label[i.item()] for i in top_dl_indices], top_dl_indices)]
                
                self.word_signal.emit(final_word, final_conf, topk_list_for_ui)
                end_sec = max(1, Tcur) / (fps or 25.0)
                segments.append((0.0, end_sec, final_word, final_conf))
        
        merged = []
        for s, e, w, c in segments:
            if merged and w == merged[-1][2]:
                merged[-1][1] = e; merged[-1][3] = max(merged[-1][3], c)
            else:
                merged.append([s, e, w, c])
        final_summary = [(float(a), float(b), str(c), float(d)) for a,b,c,d in merged]
        if not self.stop_evt.is_set():
            self.done_signal.emit(final_summary, self.video_path)

class ModernButton(QtWidgets.QPushButton):
    def __init__(self, txt: str, style="primary", parent=None):
        super().__init__(txt, parent); self.setCursor(QtCore.Qt.PointingHandCursor)
        base = {"primary": ("#3B82F6", "#2563EB", "#1D4ED8"), "secondary": ("#FFFFFF", "#F3F4F6", "#E5E7EB"), "danger": ("#EF4444", "#DC2626", "#B91C1C"), "black":  ("#111111", "#1F2937", "#0B0F19")}
        c1, c2, c3 = base.get(style, base["primary"])
        if style == "secondary":
            self.setStyleSheet(f"QPushButton {{ background:{c1}; border:2px solid #E5E7EB; border-radius:8px; padding:8px 18px; color:#374151; font-weight:600; }} QPushButton:hover {{ background:{c2}; }} QPushButton:pressed {{ background:{c3}; }}")
        else:
            self.setStyleSheet(f"QPushButton {{ background:{c1}; border:none; border-radius:8px; padding:8px 18px; color:white; font-weight:600; }} QPushButton:hover {{ background:{c2}; }} QPushButton:pressed {{ background:{c3}; }}")

# ── REPLACED OutputDisplay with selector support (minimal API change) ──
class OutputDisplay(QtWidgets.QFrame):
    def __init__(self, title: str, parent=None, show_bar=True, with_selector: bool=False):
        super().__init__(parent)
        self.setStyleSheet("QFrame {background:#FFFFFF; border:2px solid #E5E7EB; border-radius:12px;}")
        self._cand_pairs: list[tuple[str, float]] = []

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14,10,14,10)
        lay.setSpacing(6)

        lbl = QtWidgets.QLabel(title)
        lbl.setStyleSheet("font-weight:600; color:#FFFFFF;")

        self.bar = QtWidgets.QProgressBar()
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        self.bar.setStyleSheet(
            "QProgressBar {border:none; border-radius:3px; background:#F3F4F6;}"
            "QProgressBar::chunk {background:#10B981; border-radius:3px;}"
        )
        self.bar.setVisible(show_bar)

        self.txt = QtWidgets.QTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setStyleSheet("QTextEdit {border:none; background:transparent; font-size:15px; color:#1F2937;}")

        lay.addWidget(lbl)
        lay.addWidget(self.bar)
        lay.addWidget(self.txt)

        # selector panel (only for the Word card)
        self.selector_panel = None
        if with_selector:
            panel = QtWidgets.QFrame()
            panel.setStyleSheet("QFrame {background:transparent; border:none;}")
            v = QtWidgets.QVBoxLayout(panel)
            v.setContentsMargins(0,4,0,0); v.setSpacing(6)

            self.cand_group = QtWidgets.QButtonGroup(self)
            self.cand_group.setExclusive(True)
            self.cand_layout = QtWidgets.QVBoxLayout()
            self.cand_layout.setContentsMargins(0,0,0,0); self.cand_layout.setSpacing(4)
            v.addLayout(self.cand_layout)

            ctrl = QtWidgets.QHBoxLayout()
            ctrl.setSpacing(8)
            self.add_btn = ModernButton("Add Selected", "secondary")
            self.ignore_btn = ModernButton("Ignore", "danger")
            ctrl.addWidget(self.add_btn)
            ctrl.addWidget(self.ignore_btn)
            v.addLayout(ctrl)

            lay.addWidget(panel)
            self.selector_panel = panel

    def set_content(self, text: str, conf: float | None = None):
        self.txt.setPlainText(text)
        if conf is not None and self.bar.isVisible():
            self.bar.setValue(int(conf*100))
        elif self.bar.isVisible():
            self.bar.reset()

    # set the top-5 candidates to show as radio options
    def set_candidates(self, pairs: list[tuple[str, float]]):
        if not self.selector_panel:
            return
        # clear previous radios
        for btn in getattr(self, "cand_group", QtWidgets.QButtonGroup()).buttons():
            self.cand_group.removeButton(btn)
            btn.setParent(None)
        while self.cand_layout.count():
            item = self.cand_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)

        self._cand_pairs = list(pairs[:5])
        if not self._cand_pairs:
            self.selector_panel.setVisible(False)
            return

        # create radios (default top-1 checked)
        for i, (w, p) in enumerate(self._cand_pairs):
            rb = QtWidgets.QRadioButton(f"{w} ({p*100:.1f}%)")
            self.cand_group.addButton(rb, i)
            self.cand_layout.addWidget(rb)
            if i == 0:
                rb.setChecked(True)

        self.selector_panel.setVisible(True)

    # get the currently selected candidate word
    def get_selected_candidate(self) -> str | None:
        if not self.selector_panel or not self._cand_pairs:
            return None
        bid = self.cand_group.checkedId()
        if bid is None or bid < 0 or bid >= len(self._cand_pairs):
            return None
        return self._cand_pairs[bid][0]

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("SignBridge"); self.resize(1400, 950)
        self.mgr = ModelManager()
        self.dtw_mgr = DTWManager()
        self.recorder: CameraRecorder | None = None
        self.analyzer: VideoFileWorker | None = None
        self._mode = "single"
        self._is_busy = False
        api_key = "AIzaSyCa5RuXo4UjskE23WHaNnwQxYAqZrOFse4"
        self.llm = GeminiClient(api_key, model=GEMINI_MODEL, timeout=GEMINI_TIMEOUT) if api_key else None
        self._video_words: list[str] | None = None
        self._word_buffer_llm: deque[str] = deque(maxlen=32)
        # keep a copy of the latest top-5 (label, prob) for defaulting
        self._last_topk: list[tuple[str, float]] = []

        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central); root.setContentsMargins(24,16,24,16); root.setSpacing(12)
        head = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("<h2>SignBridge</h2>"); head.addWidget(title); head.addStretch()
        self.open_btn = ModernButton("📁 Open Video", "secondary")
        self.open_btn.clicked.connect(self._open_video); head.addWidget(self.open_btn)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Single Word Recognition", "Sentence (LLM)"])
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        head.addWidget(self.mode_combo)
        self.rec_btn = ModernButton("🎬 Record Clip", "primary")
        self.rec_btn.clicked.connect(self._toggle_record); head.addWidget(self.rec_btn)
        self.gen_btn = ModernButton("✏️ Generate Sentence", "secondary")
        self.gen_btn.setVisible(False); self.gen_btn.clicked.connect(self._ask_sentence)
        head.addWidget(self.gen_btn)
        self.next_btn = ModernButton("▶ Next word", "secondary")
        self.next_btn.clicked.connect(self._next_word); head.addWidget(self.next_btn)
        root.addLayout(head)

        split = QtWidgets.QHBoxLayout(); split.setSpacing(18)
        lcol = QtWidgets.QVBoxLayout(); lcol.setSpacing(14)
        self.video = QtWidgets.QLabel("Camera/Video feed ...")
        self.video.setAlignment(QtCore.Qt.AlignCenter); self.video.setMinimumSize(820, 500)
        self.video.setStyleSheet("QLabel {background:#0F172A; color:#64748B; border:2px dashed #475569; border-radius:12px;}")
        lcol.addWidget(self.video)

        outs = QtWidgets.QHBoxLayout(); outs.setSpacing(12)
        # Word card with selector enabled
        self.word_out = OutputDisplay("🔤 Word", with_selector=True); outs.addWidget(self.word_out)
        if self.word_out.selector_panel:
            self.word_out.selector_panel.setVisible(False)
        self.sent_out = OutputDisplay("📝 Sentence"); outs.addWidget(self.sent_out)

        # dark theme styles (as before)
        self.word_out.setStyleSheet("QFrame { background: #1F2937; border:0px; border-radius:12px; } QProgressBar { border:none; border-radius:3px; background:#E2E8F0; } QProgressBar::chunk { background:#22C55E; border-radius:3px; }")
        self.sent_out.setStyleSheet("QFrame { background: #1F2937; border:0px; border-radius:12px; } QProgressBar { border:none; border-radius:3px; background:#FFE4D6; } QProgressBar::chunk { background:#F97316; border-radius:3px; }")
        self.word_out.txt.setStyleSheet("background:transparent; border:none; color:#FFFFFF; font-size:15px;")
        self.sent_out.txt.setStyleSheet("background:transparent; border:none; color:#FFFFFF; font-size:15px;")

        # connect candidate selector actions
        self.word_out.add_btn.clicked.connect(self._add_selected_word)
        self.word_out.ignore_btn.clicked.connect(self._ignore_current_word)

        lcol.addLayout(outs); split.addLayout(lcol, 2)

        rcol = QtWidgets.QVBoxLayout(); rcol.setSpacing(10)
        self.cards: dict[str, QtWidgets.QFrame] = {}
        for k in MODEL_CATALOG:
            card = QtWidgets.QFrame(); self.cards[k] = card
            card.setStyleSheet("QFrame {background:#1F2937; border:2px solid #1F2937; border-radius:10px;}")
            lay = QtWidgets.QHBoxLayout(card); lay.setContentsMargins(10,6,10,6)
            lay.addWidget(QtWidgets.QLabel(f"{k}")); lay.addStretch()
            btn = ModernButton("Select", "black"); lay.addWidget(btn)
            btn.clicked.connect(lambda chk=False, name=k: self._select_model(name))
            rcol.addWidget(card)
        rcol.addStretch(); split.addLayout(rcol, 1); root.addLayout(split, 1)
        self.stat_lbl = QtWidgets.QLabel("Ready"); self.stat_lbl.setStyleSheet("color:#64748B;")
        root.addWidget(self.stat_lbl, 0, QtCore.Qt.AlignRight)

        self.mgr.loaded.connect(self._on_model_loaded)
        self.mgr.failed.connect(self._on_model_failed)
        
        self.dtw_mgr.load_library(DTW_LIBRARY_PATH)
        self._select_model(DEFAULT_MODEL_NAME, is_initial_load=True)

    def _set_busy(self, busy: bool, message: str = ""):
        self._is_busy = busy
        self.rec_btn.setEnabled(not busy)
        self.next_btn.setEnabled(not busy)
        self.open_btn.setEnabled(not busy)
        if message: self.stat_lbl.setText(message)

    def _stop_all_workers(self):
        if self.recorder: self.recorder.stop(); self.recorder.wait(); self.recorder = None
        if self.analyzer: self.analyzer.stop(); self.analyzer.wait(); self.analyzer = None

    def _on_model_loaded(self, name: str):
        self._set_busy(False, f"Model '{name}' loaded")

    def _on_model_failed(self, msg: str):
        self._set_busy(False, f"Model load error: {msg}")

    def _mode_changed(self, idx: int):
        self._mode = "llm" if idx else "single"
        self._word_buffer_llm.clear()
        self.gen_btn.setVisible(self._mode == "llm")
        self.sent_out.set_content("")

        # NEW: show/hide the top-5 selector based on mode
        if self.word_out.selector_panel:
            is_llm = (self._mode == "llm")
            self.word_out.selector_panel.setVisible(is_llm)
            if not is_llm:
                # clear any previous candidates so nothing lingers
                self.word_out.set_candidates([])


    def _select_model(self, name: str, is_initial_load=False):
        if self._is_busy: return
        self._stop_all_workers()
        for k, card in self.cards.items():
            card.findChild(ModernButton).setEnabled(k != name)
            border = "#3B82F6" if k == name else "#1F2937"
            card.setStyleSheet(f"QFrame {{background:#1F2937; border:2px solid {border}; border-radius:10px;}}")
        
        self._set_busy(True, f"Loading model '{name}'…")
        if is_initial_load:
            self.mgr.load(name)
        else:
            threading.Thread(target=self.mgr.load, args=(name,), daemon=True).start()

    def _toggle_record(self):
        if self._is_busy:
            self._stop_all_workers()
            self.rec_btn.setText("🎬 Record Clip")
            self._set_busy(False, "Recording stopped")
        else:
            self._start_record_cycle()

    def _next_word(self):
        if self._is_busy: return
        self._start_record_cycle()

    def _start_record_cycle(self):
        self._stop_all_workers()
        self.word_out.set_content("")
        if self.word_out.selector_panel:
            self.word_out.set_candidates([])
            self.word_out.selector_panel.setVisible(self._mode == "llm")
            
        self.recorder = CameraRecorder()
        self.recorder.frame_signal.connect(self._on_frame)
        self.recorder.done_signal.connect(self._on_record_done)
        self.recorder.alert_signal.connect(lambda msg: self._set_busy(False, msg))
        self.recorder.start()
        self.rec_btn.setText("⏹ Stop Recording")
        self._set_busy(True, "Recording starting…")

    @QtCore.Slot(str)
    def _on_record_done(self, temp_path: str):
        self.rec_btn.setText("🎬 Record Clip")
        self._set_busy(True, "Analyzing clip…")
        self.analyzer = VideoFileWorker(self.mgr, self.dtw_mgr, temp_path)
        self.analyzer.frame_signal.connect(self._on_frame)
        self.analyzer.word_signal.connect(self._on_word)
        self.analyzer.done_signal.connect(self._on_analysis_done)
        self.analyzer.stat_signal.connect(self.stat_lbl.setText)
        self.analyzer.alert_signal.connect(lambda msg: self._set_busy(False, msg))
        self.analyzer.start()

    @QtCore.Slot(list, str)
    def _on_analysis_done(self, summary_rows, path):
        try: os.remove(path)
        except OSError: pass
        if not summary_rows:
            self.word_out.set_content("(No word detected)")
            self._set_busy(False, "Analysis complete. No word detected.")
            return

        # In LLM mode, DO NOT auto-buffer Top-1.
        # Let the user choose via the radio buttons (Top-5) and click "Add Selected".
        if self._mode == "llm":
            self.stat_lbl.setText("Select a candidate (or Ignore), then press 'Add Selected'.")
        else:
            self.stat_lbl.setText("Analysis complete. Press 'Next' to record another word.")
        self._set_busy(False)

    
    def _open_video(self):
        if self._is_busy: return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select a video", "", "Video Files (*.mp4 *.mov *.avi *.mkv)")
        if not path: return
        self._stop_all_workers()
        self.word_out.set_content(""); self.sent_out.set_content("")
        self._video_words = None
        self.analyzer = VideoFileWorker(self.mgr, self.dtw_mgr, path)
        self.analyzer.frame_signal.connect(self._on_frame)
        self.analyzer.word_signal.connect(self._on_word)
        self.analyzer.done_signal.connect(self._on_video_file_done)
        self.analyzer.stat_signal.connect(self.stat_lbl.setText)
        self.analyzer.alert_signal.connect(lambda msg: self._set_busy(False, msg))
        self.analyzer.start()
        self._set_busy(True, f"Loading video: {os.path.basename(path)}")
        self.rec_btn.setText("🎬 Record Clip")

    @QtCore.Slot(list, str)
    def _on_video_file_done(self, summary_rows, _):
        self._set_busy(False, "Video analysis complete")
        if not summary_rows:
            self.sent_out.set_content("(No segments recognized)"); return
        lines = [f"{s:6.2f}–{e:6.2f}s: {w} ({c*100:.1f}%)" for s, e, w, c in summary_rows[:50]]
        self.sent_out.set_content("\n".join(lines))
        self._video_words = [w for i, (_,_,w,_) in enumerate(summary_rows) if i == 0 or w != summary_rows[i-1][2]]
        try: self.gen_btn.clicked.disconnect()
        except Exception: pass
        self.gen_btn.setText("✏️ Generate Sentence (Video)"); self.gen_btn.clicked.connect(self._gen_sentence_from_video)
        self.gen_btn.setVisible(True)

    def _ask_sentence(self):
        if not self._word_buffer_llm:
            self.sent_out.set_content("(No words buffered yet. Use 'Next word' to record signs.)"); return
        if not self.llm:
            self.sent_out.set_content("(Gemini not configured)"); return
        self.sent_out.set_content("Generating with Gemini…")
        words = list(self._word_buffer_llm)
        self._word_buffer_llm.clear()
        QtCore.QTimer.singleShot(0, lambda: self._gen_sentence_run(words))

    def _gen_sentence_from_video(self):
        if not self._video_words: return
        if not self.llm: self.sent_out.set_content("(Gemini not configured)"); return
        self.sent_out.set_content("Generating from video words…")
        QtCore.QTimer.singleShot(0, lambda: self._gen_sentence_run(self._video_words))

    def _gen_sentence_run(self, words: list[str]):
        try:
            sent = (self.llm.glosses_to_sentence(words) or "").strip()
            self.sent_out.set_content(sent if sent else "(LLM returned empty)")
        except Exception as e:
            self.sent_out.set_content("(LLM error)"); self.stat_lbl.setText(f"Gemini error: {e}")

    @QtCore.Slot(np.ndarray)
    def _on_frame(self, frame):
        qimg = QtGui.QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QtGui.QImage.Format_BGR888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video.setPixmap(pix)

    @QtCore.Slot(str, float, list)
    def _on_word(self, word: str, conf: float, topk: list):
        main_line = f"{word.upper()}  ({conf*100:.1f} %)"

        dl_word = topk[0][0]
        if word != dl_word:
            main_line = f"{word.upper()} (Fused Prediction)"

        other_lines = [f"DL Model: {dl_word} ({topk[0][1]*100:.1f}%)"]
        for i, (w, c) in enumerate(topk[1:4], start=2):
            other_lines.append(f"{i}. {w} ({c*100:.1f} %)")

        full_text = main_line + "\n" + "\n".join(other_lines)
        self.word_out.set_content(full_text, conf)

        # NEW: only show/populate candidates in LLM mode
        if self._mode == "llm":
            self.word_out.set_candidates(topk[:5])
            self._last_topk = topk[:5]
            if self.word_out.selector_panel:
                self.word_out.selector_panel.setVisible(True)
        else:
            # hide & clear in single-word mode
            if self.word_out.selector_panel:
                self.word_out.selector_panel.setVisible(False)
            self.word_out.set_candidates([])


    # --- new: buffer selected candidate; default to top-1 if none selected
    def _add_selected_word(self):
        if not self._last_topk:
            self.stat_lbl.setText("No candidates available to add.")
            return
        chosen = self.word_out.get_selected_candidate()
        if not chosen:
            chosen = self._last_topk[0][0]  # default to highest accuracy
        self._word_buffer_llm.append(str(chosen))
        self.stat_lbl.setText(f"'{chosen}' added to buffer ({len(self._word_buffer_llm)} total).")

    # --- new: ignore current prediction
    def _ignore_current_word(self):
        self.stat_lbl.setText("Current word ignored. You can record or open the next clip.")

    def closeEvent(self, e: QtGui.QCloseEvent):
        self._stop_all_workers()
        super().closeEvent(e)

def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    wnd = MainWindow(); wnd.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
