# Evaluate_CM_Only.py — save ONLY confusion-matrix PNGs with model name in title/filename
import os, json, cv2
from PIL import Image
from collections import OrderedDict

import numpy as np
import torch
import torch.utils.data as data_utl
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# --- Model & Dataset Imports (same env as training) ---
from custom_models_MultiModal import I3DFeatureExtractor, ImprovedSignLanguageModel
from pytorch_i3d import InceptionI3d

CONFIG = {
    "ckpt_path": "C:/Users/John/Desktop/Model/New_Model/law_gouvernment.pth",  # fused checkpoint
    "ablations": ["video_only", "pose_only", "dual_no_gate", "fused"],

    "split_file": "D:/Downloads/law_government.wlasl.json",
    "roots": {
        "word": "C:/Users/John/Desktop/Archive/wlasl-complete/videos",
        "pose": "C:/Users/John/Desktop/PoseData_100_npy_preprocessed_FIXED",
    },

    "num_frames": 64,
    "num_keypoints": 54,
    "resize": (224, 224),
    "batch_size": 8,
    "num_workers": 8,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "use_amp": True,
    "save_dir": "eval_outputs_cm",
}

# ---------------- Split helpers ----------------
def detect_split_schema(obj):
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "gloss" in obj[0]:
        return "wlasl"
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, dict) and "action" in v:
                return "nslt"
        return "nslt"
    raise TypeError(f"Unknown split file format: {type(obj).__name__}")

def build_label_map(split_file):
    with open(split_file, "r") as f:
        data = json.load(f)
    schema = detect_split_schema(data)
    if schema == "wlasl":
        labels = sorted({item["gloss"] for item in data if "gloss" in item})
    else:
        labels = sorted({v["action"][0] for v in data.values() if "action" in v and v["action"]})
    return {name: i for i, name in enumerate(labels)}

def _resolve_video_path(root_word, vid, gloss=None, split=None, exts=(".mp4", ".avi", ".mov", ".mkv")):
    cands = []
    for ext in exts:
        cands.extend([
            os.path.join(root_word, "videos", f"{vid}{ext}"),
            os.path.join(root_word, f"{vid}{ext}"),
        ])
        if split and gloss:
            cands.append(os.path.join(root_word, split, gloss, f"{vid}{ext}"))
        if gloss:
            cands.append(os.path.join(root_word, gloss, f"{vid}{ext}"))
    for p in cands:
        if os.path.exists(p):
            return p
    return None

# ---------------- Video loader ----------------
def load_rgb_frames_from_video(vid_root, vid, start, num, resize=(224, 224), gloss=None, split=None):
    video_path = _resolve_video_path(vid_root, vid, gloss=gloss, split=split)
    if video_path is None:
        return np.zeros((num, resize[1], resize[0], 3), dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    for _ in range(min(num, max(0, total_frames - start))):
        ok, img = cap.read()
        if not ok: break
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        if w < 226 or h < 226:
            d = 226. - min(w, h); sc = 1 + d / min(w, h)
            img = cv2.resize(img, dsize=(0, 0), fx=sc, fy=sc)
        if h > resize[1] or w > resize[0]:
            img = cv2.resize(img, resize, interpolation=cv2.INTER_LINEAR)
        frames.append((img.astype(np.float32) / 255.0))
    cap.release()

    if len(frames) < num:
        pad = np.zeros((num - len(frames),) + frames[0].shape, dtype=np.float32) if frames \
              else np.zeros((num, resize[1], resize[0], 3), dtype=np.float32)
        frames = frames + [*pad]
    return np.asarray(frames, dtype=np.float32)

# ---------------- Dataset ----------------
def make_dataset(split_file, split, root, min_frames=9):
    with open(split_file, "r") as f:
        data = json.load(f)
    schema = detect_split_schema(data)
    dataset = []

    if schema == "wlasl":
        kept = missing = short = 0
        for item in data:
            gloss = item.get("gloss")
            for inst in item.get("instances", []):
                if inst.get("split") != split: continue
                vid = str(inst.get("video_id"))
                vp = _resolve_video_path(root["word"], vid, gloss=gloss, split=split)
                if vp is None: missing += 1; continue
                cap = cv2.VideoCapture(vp); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); cap.release()
                if nf < min_frames: short += 1; continue
                dataset.append((vid, gloss, nf)); kept += 1
        print(f"[make_dataset:WLASL] split={split} kept={kept} missing={missing} too_short={short}")
        return dataset

    kept = missing = short = 0
    for vid, info in data.items():
        if info.get("subset") != split: continue
        vp = os.path.join(root["word"], f"{vid}.mp4")
        if not os.path.exists(vp): missing += 1; continue
        cap = cv2.VideoCapture(vp); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); cap.release()
        if nf < min_frames: short += 1; continue
        label = info.get("action", [""])[0]
        dataset.append((vid, label, nf)); kept += 1
    print(f"[make_dataset:NSLT] split={split} kept={kept} missing={missing} too_short={short}")
    return dataset

class VideoTransforms:
    def __init__(self, resize=(224, 224)):
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(resize),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    def __call__(self, video_np):
        frames_t = []
        for frame in video_np:
            pil = Image.fromarray((frame * 255.0).astype(np.uint8))
            frames_t.append(self.transform(pil))
        return torch.stack(frames_t, dim=1)  # (3, T, H, W)

class EvaluationDataset(data_utl.Dataset):
    """TEST split with centered temporal crop; deterministic transforms; pad/trim to T."""
    def __init__(self, split_file, root, label_map, num_frames, num_keypoints=54, resize=(224, 224)):
        with open(split_file, "r") as f:
            data = json.load(f)
        self.schema = detect_split_schema(data)
        self.data = make_dataset(split_file, 'test', root)
        self.root = root
        self.label_map = label_map
        self.num_frames = num_frames
        self.num_keypoints = num_keypoints
        self.transforms = VideoTransforms(resize=resize)

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        vid, label_name, nf = self.data[idx]
        start_f = max(0, (nf - self.num_frames) // 2)

        gloss_for_path = label_name if self.schema == "wlasl" else None
        imgs = load_rgb_frames_from_video(
            self.root['word'], vid, start_f, self.num_frames,
            resize=CONFIG["resize"], gloss=gloss_for_path, split='test'
        )
        if imgs.shape[0] < self.num_frames:
            pad = np.zeros((self.num_frames - imgs.shape[0], *imgs.shape[1:]), dtype=np.float32)
            imgs = np.concatenate([imgs, pad], axis=0)
        video_tensor = self.transforms(imgs)  # (3, T, H, W)

        pose_path = os.path.join(self.root['pose'], vid + '.npy')
        try:
            pose_np = np.load(pose_path)
        except FileNotFoundError:
            pose_np = np.zeros((self.num_frames, self.num_keypoints, 4), dtype=np.float32)

        if pose_np.shape[0] > self.num_frames:
            pose_np = pose_np[start_f: start_f + self.num_frames]
        elif pose_np.shape[0] < self.num_frames:
            pad = np.zeros((self.num_frames - pose_np.shape[0], self.num_keypoints, 4), dtype=np.float32)
            pose_np = np.concatenate([pose_np, pad], axis=0)

        pose_tensor = torch.from_numpy(pose_np).float()
        label_tensor = torch.tensor(self.label_map[label_name], dtype=torch.long)
        return video_tensor, pose_tensor, label_tensor, vid

# ---------------- Ablation helpers ----------------
def _extract_branch_logits(model_output):
    """Return (fused, pose_branch, video_branch) logits if available."""
    if isinstance(model_output, tuple):
        fused = model_output[0]
        pose_b = model_output[1] if len(model_output) > 1 else None
        vid_b  = model_output[2] if len(model_output) > 2 else None
        return fused, pose_b, vid_b
    return model_output, None, None

def _select_logits_or_mask_inputs(model, videos, poses, ablation, use_amp):
    # Probe once
    out = model(videos, poses)
    fused, pose_b, vid_b = _extract_branch_logits(out)

    if ablation == "video_only":
        if vid_b is not None: return vid_b
        poses_z = torch.zeros_like(poses)
        with torch.amp.autocast("cuda") if use_amp and videos.is_cuda else torch.cuda.amp.autocast(enabled=False):
            return _extract_branch_logits(model(videos, poses_z))[0]

    if ablation == "pose_only":
        if pose_b is not None: return pose_b
        videos_z = torch.zeros_like(videos)
        with torch.amp.autocast("cuda") if use_amp and videos.is_cuda else torch.cuda.amp.autocast(enabled=False):
            return _extract_branch_logits(model(videos_z, poses))[0]

    if ablation == "dual_no_gate":
        if (pose_b is not None) and (vid_b is not None):
            return 0.5 * (pose_b + vid_b)
        return fused

    return fused  # fused

# ---------------- Evaluation ----------------
@torch.no_grad()
def evaluate_collect_preds(model, dataloader, device, ablation, use_amp):
    model.eval()
    y_true, y_pred = [], []

    pbar = tqdm(dataloader, desc=f"TEST [{ablation}] → CM only", ncols=100, leave=False)
    for videos, poses, labels, _ in pbar:
        videos = videos.to(device, non_blocking=True)
        poses  = poses.to(device,  non_blocking=True)
        logits = _select_logits_or_mask_inputs(model, videos, poses, ablation, use_amp)
        preds  = torch.argmax(logits, dim=1)

        y_true.append(labels.numpy())
        y_pred.append(preds.cpu().numpy())

    return np.concatenate(y_true), np.concatenate(y_pred)

def save_cm_png(cm, save_dir, ablation, ckpt_stem):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(cm, interpolation='nearest')
    title = f"Confusion Matrix — {ablation} —  ({ckpt_stem})"
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    out_png = os.path.join(save_dir, f"confusion_matrix_{ablation}_{ckpt_stem}.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[saved] {out_png}")

# ---------------- Utilities ----------------
def _load_checkpoint_into_model(model, ckpt_path, device):
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and any(k in ckpt for k in ["state_dict", "model", "model_state", "model_state_dict"]):
        state_dict = ckpt.get("state_dict") or ckpt.get("model") or ckpt.get("model_state") or ckpt.get("model_state_dict")
        if state_dict is None: state_dict = ckpt
    else:
        state_dict = ckpt
    clean_state = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    if missing or unexpected:
        print(f"[WARN] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:    print("  Missing (first 10):", missing[:10])
        if unexpected: print("  Unexpected (first 10):", unexpected[:10])

# ---------------- Main ----------------
def main():
    cfg = CONFIG
    device = torch.device(cfg["device"])
    os.makedirs(cfg["save_dir"], exist_ok=True)
    print(f"Device: {device}")

    # Label map
    label_map = build_label_map(cfg["split_file"])
    num_classes = len(label_map)
    print(f"Classes: {num_classes}")

    # Dataset & loader
    root = {"word": cfg["roots"]["word"], "pose": cfg["roots"]["pose"]}
    ds_test = EvaluationDataset(
        split_file=cfg["split_file"], root=root, label_map=label_map,
        num_frames=cfg["num_frames"], num_keypoints=cfg["num_keypoints"],
        resize=tuple(cfg["resize"])
    )
    dl_test = DataLoader(ds_test, batch_size=cfg["batch_size"], shuffle=False,
                         num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    print(f"TEST samples: {len(ds_test)}")

    # Model init (same as training)
    i3d = InceptionI3d(2000, in_channels=3)
    feat_extractor = I3DFeatureExtractor(i3d)
    model = ImprovedSignLanguageModel(
        i3d_feature_extractor=feat_extractor,
        num_classes=num_classes,
        pose_feature_dim=512,
        video_feature_dim=1024
    ).to(device)
    torch.backends.cudnn.benchmark = (device.type == "cuda")

    # Load checkpoint once per ablation for reproducibility
    ckpt_stem = os.path.splitext(os.path.basename(cfg["ckpt_path"]))[0]
   

    for ablation in cfg["ablations"]:
        print("\n" + "=" * 35)
        print(f" [{ablation}]  loading ckpt: {cfg['ckpt_path']}")
        print("=" * 35)
        _load_checkpoint_into_model(model, cfg["ckpt_path"], device)

        y_true, y_pred = evaluate_collect_preds(model, dl_test, device, ablation, cfg["use_amp"])
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
        save_cm_png(cm, cfg["save_dir"], ablation, ckpt_stem)

if __name__ == "__main__":
    main()
