import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import json
import os
from tqdm import tqdm
import wandb  # For experiment tracking
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from collections import defaultdict
import cv2
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, ToTensor
import torchvision.transforms as transforms
from PIL import Image
import random
import time
from torch.cuda import amp
import torch.nn as nn
from collections import defaultdict

# Import your models
from custom_models_MultiModal import ImprovedSignLanguageModel, I3DFeatureExtractor

from pytorch_i3d import InceptionI3d

# Environment setup
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(map(str, range(torch.cuda.device_count())))


def _class_indices(dataset, label_map):
    """Return {class_idx: [sample_indices,...]} built from dataset.data."""
    by_cls = defaultdict(list)
    for i, (_, gloss, *_rest) in enumerate(dataset.data):
        by_cls[label_map[gloss]].append(i)
    return by_cls

def make_oversampler(dataset, label_map):
    """
    Oversample minority classes via WeightedRandomSampler.
    One weight per sample: w_i = 1 / freq(class_i)
    """
    by_cls = _class_indices(dataset, label_map)
    counts = {c: len(ix) for c, ix in by_cls.items()}

    weights = np.zeros(len(dataset), dtype=np.float32)
    for c, idxs in by_cls.items():
        w = 1.0 / max(1, counts[c])
        weights[idxs] = w
    sampler = torch.utils.data.WeightedRandomSampler(
        weights.tolist(), num_samples=len(dataset), replacement=True
    )
    return sampler

def make_undersampler(dataset, label_map, max_per_class=None, seed=0):
    """
    Undersample majority classes by capping each class to the same (or given) count.
    Returns a SubsetRandomSampler over the selected indices.
    """
    rng = np.random.default_rng(seed)
    by_cls = _class_indices(dataset, label_map)
    if max_per_class is None:
        max_per_class = min(len(v) for v in by_cls.values())  # balance to minority count

    chosen = []
    for _, idxs in by_cls.items():
        if len(idxs) > max_per_class:
            chosen.extend(rng.choice(idxs, size=max_per_class, replace=False).tolist())
        else:
            chosen.extend(idxs)
    rng.shuffle(chosen)
    sampler = torch.utils.data.SubsetRandomSampler(chosen)
    return sampler


class VideoTransforms:
    """Video transforms for validation (no augmentation)."""
    
    def __init__(self, resize=(224, 224)):
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(resize),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, video):
        # video is a NumPy array of frames: (T, H, W, C)
        transformed_frames = []
        for frame in video:
            pil_frame = Image.fromarray(np.uint8(frame * 255))
            transformed_frames.append(self.transform(pil_frame))
        
        # Stack frames and rearrange to (C, T, H, W)
        return torch.stack(transformed_frames, dim=1)


class VideoAugTransforms:
    """Video transforms for training (clip-consistent aug)."""
    def __init__(self, resize=(224, 224)):
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(resize)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

    def __call__(self, video):  # video: (T,H,W,C) in [0,1]
        # sample once per clip to avoid temporal flicker
        use_cj   = (random.random() < 0.1)
        use_blur = (random.random() < 0.2)
        color = transforms.ColorJitter(0.2, 0.2, 0.2, 0.1)
        blur  = transforms.GaussianBlur(5, (0.1, 1.5))

        frames = []
        for frame in video:
            pil = Image.fromarray(np.uint8(frame * 255))
            x = self.to_tensor(pil)
            x = self.resize(x)
            if use_cj:   x = color(x)
            if use_blur: x = blur(x)
            x = self.norm(x)
            frames.append(x)
        return torch.stack(frames, dim=1)  # (C,T,H,W)


def load_rgb_frames_from_video(vid_root, vid, start, num, resize=(224, 224)):
    """Load RGB frames from video file."""
    video_path = os.path.join(vid_root, vid + '.mp4')
    if not os.path.exists(video_path):
        print(f"Warning: Video not found at {video_path}")
        return np.zeros((num, resize[1], resize[0], 3), dtype=np.float32)
    
    vidcap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    vidcap.set(cv2.CAP_PROP_POS_FRAMES, start)
    
    for _ in range(min(num, total_frames - start)):
        success, img = vidcap.read()
        if not success:
            break
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Basic resizing and normalization
        h, w, c = img.shape
        if w < 226 or h < 226:
            d = 226. - min(w, h)
            sc = 1 + d / min(w, h)
            img = cv2.resize(img, dsize=(0, 0), fx=sc, fy=sc)
        if h > resize[1] or w > resize[0]:
            img = cv2.resize(img, resize, interpolation=cv2.INTER_LINEAR)
        
        img = (img / 255.)  # Normalize to [0, 1]
        frames.append(img)
    
    vidcap.release()
    return np.asarray(frames, dtype=np.float32)


import os, json, cv2

def _try_paths(root_word, split, gloss, video_id, exts=(".mp4", ".avi", ".mov", ".mkv")):
    """
    Try a few common local layouts for WLASL dumps:
      1) <root>/videos/<video_id>.<ext>
      2) <root>/<video_id>.<ext>
      3) <root>/<split>/<gloss>/<video_id>.<ext>
      4) <root>/<gloss>/<video_id>.<ext>
    Returns the first path that exists, else None.
    """
    candidates = []
    for ext in exts:
        candidates.extend([
            os.path.join(root_word, "videos", f"{video_id}{ext}"),
            os.path.join(root_word, f"{video_id}{ext}"),
            os.path.join(root_word, split, gloss, f"{video_id}{ext}"),
            os.path.join(root_word, gloss, f"{video_id}{ext}"),
        ])
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def make_dataset(split_file, split, root, min_frames=9):

    dataset = []
    with open(split_file, "r") as f:
        data = json.load(f)  # list of {gloss, instances, ...}

    kept, missing, too_short = 0, 0, 0
    for item in data:
        gloss = item.get("gloss")
        for inst in item.get("instances", []):
            if inst.get("split") != split:
                continue

            video_id    = str(inst.get("video_id"))
            frame_start = int(inst.get("frame_start", 1)) 
            frame_end   = int(inst.get("frame_end", -1))

            # locate local file
            video_path = _try_paths(root["word"], split, gloss, video_id)
            if video_path is None:
                missing += 1
                continue

            # count frames
            cap = cv2.VideoCapture(video_path)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if nf < min_frames:
                too_short += 1
                continue

            dataset.append((video_id, gloss, frame_start, frame_end, nf))
            kept += 1

    print(f"[WLASL make_dataset] split={split} -> kept={kept}, missing={missing}, too_short={too_short}")
    return dataset

import json

def detect_split_schema(obj):
    """Return 'wlasl' for list-of-gloss, 'nslt' for dict-with-action."""
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "gloss" in obj[0]:
        return "wlasl"
    if isinstance(obj, dict):
        # peek one value
        for v in obj.values():
            if isinstance(v, dict) and "action" in v:
                return "nslt"
        return "nslt"  # fallback if your old JSON uses dict form
    raise TypeError(f"Unknown split file format: {type(obj).__name__}")

def build_label_map(split_file):
    """Return {label_name -> index} compatible with either WLASL or NSLT JSON."""
    with open(split_file, "r") as f:
        data = json.load(f)
    schema = detect_split_schema(data)

    if schema == "wlasl":
        # labels are gloss strings
        all_labels = sorted({item["gloss"] for item in data if "gloss" in item})
    else:  # nslt dict
        all_labels = sorted({v["action"][0] for v in data.values() if "action" in v and v["action"]})
    return {name: i for i, name in enumerate(all_labels)}




def get_num_class(split_file):
    """Get number of classes from split file."""
    with open(split_file, 'r') as f:
        data = json.load(f)
    return len(set(v['action'][0] for v in data.values()))


class MultiModalDataset(Dataset):
    """
    Multi-modal dataset that loads videos on the fly and pose data.
    """
    
    def __init__(self, split_file, split, root, label_map, transforms=None, num_frames=64):
        self.split = split
        self.data = make_dataset(split_file, split, root)
        self.root = root
        self.label_map = label_map
        self.num_frames = num_frames
        self.transforms = transforms
        
        print(f"Loaded {len(self.data)} samples for {split} split")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        vid, label, _, _, nf = self.data[idx]
        
        # Deterministic center-cropping for validation, random for training
        if self.split == 'train':
            start_f = random.randint(0, nf - self.num_frames - 1) if nf > self.num_frames else 0
        else:  # validation
            start_f = max(0, (nf - self.num_frames) // 2)
        
        # Load video frames
        imgs = load_rgb_frames_from_video(self.root['word'], vid, start_f, self.num_frames)
        
        # Pad video if necessary
        if imgs.shape[0] < self.num_frames:
            padding = np.zeros((self.num_frames - imgs.shape[0], *imgs.shape[1:]), dtype=np.float32)
            imgs = np.concatenate([imgs, padding], axis=0)
        
        # Apply transforms
        if self.transforms:
            video_tensor = self.transforms(imgs)
        else:
            video_tensor = torch.from_numpy(imgs.transpose([3, 0, 1, 2]))  # (C, T, H, W)
        
        # Load pose data with alignment
        pose_path = os.path.join(self.root['pose'], vid + '.npy')
        try:
            pose_data = np.load(pose_path)
        except FileNotFoundError:
            print(f"Warning: Pose data not found for video ID '{vid}' at: {pose_path}")
            pose_data = np.zeros((self.num_frames, 54, 4), dtype=np.float32)
        
        # Align pose data with video clip
        if pose_data.shape[0] > self.num_frames:
            pose_data = pose_data[start_f : start_f + self.num_frames]
        elif pose_data.shape[0] < self.num_frames:
            padding = np.zeros((self.num_frames - pose_data.shape[0], *pose_data.shape[1:]), dtype=np.float32)
            pose_data = np.concatenate([pose_data, padding], axis=0)
        
        pose_tensor = torch.from_numpy(pose_data).float()
        label_tensor = torch.tensor(self.label_map[label], dtype=torch.long)
        
        return video_tensor, pose_tensor, label_tensor, vid


class PoseAugmentation:
    """Pose data augmentation for training."""
    
    def __init__(self, rotation_range=0.1, noise_scale=0.02, dropout_prob=0.1):
        self.rotation_range = rotation_range
        self.noise_scale = noise_scale
        self.dropout_prob = dropout_prob
    
    def __call__(self, pose_data):
        """Apply random augmentations."""
        augmented = pose_data.copy()
        
        # Random rotation around Y-axis
        if np.random.random() > 0.5:
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a]
            ])
            augmented[:, :, :3] = np.dot(pose_data[:, :, :3], rotation_matrix.T)
        
        # Add Gaussian noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, self.noise_scale, pose_data[:, :, :3].shape)
            augmented[:, :, :3] += noise
        
        # Joint dropout
        if np.random.random() < self.dropout_prob:
            num_joints = pose_data.shape[1]
            drop_mask = np.random.random(num_joints) < 0.1
            augmented[:, drop_mask, :3] = 0
            augmented[:, drop_mask, 3] = 0
        
        return augmented


def get_dataloaders(
    root_dir, split_file, batch_size, num_workers, num_frames, label_map,
    balance: str = "none",                    # "none" | "oversample" | "undersample"
    undersample_max_per_class: int | None = None,
):
    """Create data loaders for training and validation with optional class balancing."""
    dataloaders = {}

    for split in ['train', 'val']:
        transform = VideoAugTransforms(resize=(224, 224)) if split == 'train' else VideoTransforms(resize=(224, 224))

        dataset = MultiModalDataset(
            split_file, split, root_dir, label_map,
            transforms=transform, num_frames=num_frames
        )

        sampler = None
        shuffle = (split == 'train')  # default
        if split == 'train':
            if balance == "oversample":
                sampler = make_oversampler(dataset, label_map)
                shuffle = False
                print("[balancing] using oversampling with WeightedRandomSampler")
            elif balance == "undersample":
                sampler = make_undersampler(dataset, label_map, undersample_max_per_class)
                shuffle = False
                print(f"[balancing] using undersampling (max_per_class={undersample_max_per_class})")

            # Optional: show class histogram before balancing
            cls_hist = defaultdict(int)
            for _, gloss, *_ in dataset.data:
                cls_hist[label_map[gloss]] += 1
            print(f"[train distribution] classes={len(cls_hist)}  "
                  f"min={min(cls_hist.values())}  max={max(cls_hist.values())}  total={len(dataset)}")

        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
        )

    return dataloaders



class MultiModalTrainer:
    """
    Advanced trainer with selective fine-tuning and mixed precision.
    """
    
    def __init__(self, model, dataloaders, device, config):
        self.model = model.to(device)
        self.dataloaders = dataloaders
        self.device = device
        self.config = config
        
        # Setup selective fine-tuning
        self._setup_selective_finetuning()
        
        # Setup optimizer with differential learning rates
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.aux_pose_max  = 0.20
        self.aux_video_max = 0.10
        # Mixed precision training
        self.scaler = amp.GradScaler()
        
        # Tracking
        self.best_val_acc = 0.0
        self.no_improve = 0
        
        # Create checkpoint directory
        self.ckpt_dir = "./checkpoints"
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def _setup_selective_finetuning(self):
        print("Setting up selective fine-tuning...")

        model = self.model.module if hasattr(self.model, 'module') else self.model
        feature_extractor = getattr(model, "feature_extractor", None)
        if feature_extractor is None:
            print("[WARN] No feature_extractor found on model; skipping selective FT.")
            return

        # 1) Freeze everything by default
        for p in feature_extractor.parameters():
            p.requires_grad = False

        # 2) (Optional) unfreeze top blocks if you want minor adaptation
        for name, p in feature_extractor.named_parameters():
            if "Mixed_5b" in name or "Mixed_5c" in name or "Conv3d_5c" in name:
                p.requires_grad = True

        # 3) Freeze all BatchNorm stats & affine to avoid small-batch drift
        bn_frozen, bn_total = 0, 0
        for m in feature_extractor.modules():
            if isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
                bn_total += 1
                m.eval()
                m.track_running_stats = True
                # Freeze gamma/beta
                for p in m.parameters(recurse=False):
                    p.requires_grad = False
                bn_frozen += 1
        print(f"Frozen BatchNorm layers: {bn_frozen}/{bn_total}")

    
    def _setup_optimizer(self):
        model_ref = self.model.module if hasattr(self.model, 'module') else self.model

        def wd_filter(named_params, wd):
            # named_params: iterable of (name, param)
            decay, no_decay = [], []
            for n, p in named_params:
                if p.requires_grad:
                    if p.dim() == 1 or n.endswith(".bias") or "norm" in n.lower() or "bn" in n.lower():
                        no_decay.append(p)
                    else:
                        decay.append(p)
            groups = []
            if decay:
                groups.append({'params': list(decay), 'lr': self.config['lr'], 'weight_decay': wd})
            if no_decay:
                groups.append({'params': list(no_decay), 'lr': self.config['lr'], 'weight_decay': 0.0})
            return groups

        # I3D finetune group (lower LR)
        i3d_finetune = [p for p in model_ref.feature_extractor.parameters() if p.requires_grad]
        param_groups = []
        if i3d_finetune:
            param_groups.append({'params': list(i3d_finetune), 'lr': self.config['lr'] * 0.1, 'name': 'i3d_finetune'})

        # Pose encoder
        if hasattr(model_ref, 'pose_encoder'):
            param_groups.append({'params': list(model_ref.pose_encoder.parameters()),
                                'lr': self.config['lr'] * 0.5, 'name': 'pose_encoder'})

        # Fusion + temporal/LSTM head
        if hasattr(model_ref, 'fusion'):
            param_groups.append({'params': list(model_ref.fusion.parameters()),
                                'lr': self.config['lr'], 'name': 'fusion'})
        if hasattr(model_ref, 'lstm_head'):
            param_groups.append({'params': list(model_ref.lstm_head.parameters()),
                                'lr': self.config['lr'], 'name': 'lstm_head'})
        if hasattr(model_ref, 'temporal_head'):
            param_groups.append({'params': list(model_ref.temporal_head.parameters()),
                                'lr': self.config['lr'], 'name': 'temporal_head'})

        # Projections & AUX heads
        for name in ['video_proj', 'pose_proj', 'pose_aux_head', 'video_aux_head']:
            if hasattr(model_ref, name):
                param_groups.append({'params': list(getattr(model_ref, name).parameters()),
                                    'lr': self.config['lr'], 'name': name})

        # Normalize all groups to lists (avoid generators)
        for g in param_groups:
            if not isinstance(g['params'], list):
                g['params'] = list(g['params'])

        # Leftovers (split into wd / no-wd)
        seen_ids = {id(p) for g in param_groups for p in g['params']}
        leftovers_named = [(n, p) for n, p in list(model_ref.named_parameters())
                        if p.requires_grad and id(p) not in seen_ids]
        param_groups += wd_filter(leftovers_named, self.config['weight_decay'])

        print("Optimizer parameter groups:")
        for g in param_groups:
            name = g.get('name', '(misc)')
            lr = g['lr']
            wd = g.get('weight_decay', self.config['weight_decay'])
            # ensure length works
            if not isinstance(g['params'], list):
                g['params'] = list(g['params'])
            print(f"  {name}: {len(g['params'])} tensors, lr={lr}, wd={wd}")

        # Set global wd=0; we specify per-group wd above
        return optim.AdamW(param_groups, weight_decay=0.0)


    
    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        return optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.config['num_epochs'], eta_min=1e-7
        )
    
    def train_epoch(self, epoch):
        """Train for one epoch with gradient accumulation."""
        self.model.train()
        train_loss = 0.0
        train_correct = 0
        train_seen = 0

        accum_steps = self.config.get('accum_steps', 1)
        max_norm = 1.0

        # Aux weights ramp (epochs 1..5), with safe defaults if attrs missing
        aux_pose_cap  = getattr(self, "aux_pose_max", 0.1)
        aux_video_cap = getattr(self, "aux_video_max", 0.2)
        pose_w  = min(aux_pose_cap,  (epoch + 1) / 5.0 * aux_pose_cap)
        video_w = min(aux_video_cap, (epoch + 1) / 5.0 * aux_video_cap)

        self.optimizer.zero_grad(set_to_none=True)
        bar = tqdm(self.dataloaders["train"], ncols=100, leave=False,
                desc=f"Training Epoch {epoch+1}")

        for step, (videos, poses, labels, vids) in enumerate(bar, 1):
            videos = videos.to(self.device, non_blocking=True)
            poses  = poses.to(self.device,  non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Mixed precision (new API)
            with torch.amp.autocast("cuda"):
                outputs = self.model(videos, poses)

                # Handle tuple/non-tuple model outputs
                if isinstance(outputs, tuple):
                    main, aux_pose, aux_video = (outputs + (None, None))[:3]
                    loss = self.criterion(main, labels) / accum_steps
                    if aux_pose is not None:
                        loss = loss + pose_w  * self.criterion(aux_pose, labels)  / accum_steps
                    if aux_video is not None:
                        loss = loss + video_w * self.criterion(aux_video, labels) / accum_steps
                    main_pred = main
                else:
                    loss = self.criterion(outputs, labels) / accum_steps
                    main_pred = outputs

            # Backward with grad scaling
            self.scaler.scale(loss).backward()

            # Optimizer step every accum_steps
            if step % accum_steps == 0:
                # Unscale then clip before stepping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            # Stats (undo division by accum_steps when summing)
            bsz = videos.size(0)
            train_loss   += loss.item() * accum_steps * bsz
            train_correct += main_pred.argmax(1).eq(labels).sum().item()
            train_seen   += bsz

            bar.set_postfix(
                loss=f"{train_loss/max(1,train_seen):.4f}",
                acc=f"{100*train_correct/max(1,train_seen):5.2f}%",
                pose_w=f"{pose_w:.2f}",
                vid_w=f"{video_w:.2f}"
            )

        # Handle leftover grads if the last batch didn't trigger a step
        if (step % accum_steps) != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

        epoch_loss = train_loss / max(1, train_seen)
        epoch_acc  = 100.0 * train_correct / max(1, train_seen)
        return epoch_loss, epoch_acc

    
    def validate_epoch(self, epoch):
        """Validate for one epoch."""
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_seen = 0

        # Mirror the same aux ramp as training 
        aux_pose_cap  = getattr(self, "aux_pose_max", 0.1)
        aux_video_cap = getattr(self, "aux_video_max", 0.2)
        pose_w  = min(aux_pose_cap,  (epoch + 1) / 5.0 * aux_pose_cap)
        video_w = min(aux_video_cap, (epoch + 1) / 5.0 * aux_video_cap)

        with torch.no_grad(), torch.amp.autocast("cuda"):
            val_bar = tqdm(self.dataloaders["val"], ncols=100, leave=False,
                        desc=f"Validation Epoch {epoch+1}")

            for val_videos, val_poses, val_labels, val_vids in val_bar:
                val_videos = val_videos.to(self.device, non_blocking=True)
                val_poses  = val_poses.to(self.device,  non_blocking=True)
                val_labels = val_labels.to(self.device, non_blocking=True)

                val_outputs = self.model(val_videos, val_poses)

                if isinstance(val_outputs, tuple):
                    main, aux_pose, aux_video = (val_outputs + (None, None))[:3]
                    loss = self.criterion(main, val_labels)
                    if aux_pose is not None:
                        loss = loss + pose_w  * self.criterion(aux_pose, val_labels)
                    if aux_video is not None:
                        loss = loss + video_w * self.criterion(aux_video, val_labels)
                    main_pred = main
                else:
                    loss = self.criterion(val_outputs, val_labels)
                    main_pred = val_outputs

                bsz = val_videos.size(0)
                val_loss   += loss.item() * bsz
                val_correct += (main_pred.argmax(1) == val_labels).sum().item()
                val_seen   += bsz

        val_epoch_loss = val_loss / max(1, val_seen)
        val_epoch_acc  = 100.0 * val_correct / max(1, val_seen)
        return val_epoch_loss, val_epoch_acc

    
    def train(self):
        """Main training loop."""
        print("Starting training...")
        since = time.time()
        
        for epoch in range(self.config['num_epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            print(f"train loss {train_loss:.4f} | train acc {train_acc:5.2f}%")
            
            # Update scheduler
            self.scheduler.step()
            
            # Validate every val_every epochs
            if (epoch + 1) % self.config['val_every'] == 0:
                val_loss, val_acc = self.validate_epoch(epoch)
                print(f"val   loss {val_loss:.4f} | val   acc {val_acc:5.2f}%")
                
                # Save checkpoint
                tag = f"e{epoch:03d}_{val_acc:.1f}"
                torch.save(self.model.state_dict(), f"{self.ckpt_dir}/ckpt_{tag}.pth")
                
                # Save best model
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self.no_improve = 0
                    torch.save(self.model.state_dict(), f"{self.ckpt_dir}/best.pth")
                    print("↑ new best model saved")
                else:
                    self.no_improve += 1
                    if self.no_improve >= self.config['early_patience']:
                        print(f"Early stopping – no val improvement for {self.config['early_patience']} validation cycles.")
                        break
                
                # Log to wandb if available
                if 'wandb' in globals():
                    wandb.log({
                        'epoch': epoch,
                        'train_loss': train_loss,
                        'train_acc': train_acc,
                        'val_loss': val_loss,
                        'val_acc': val_acc,
                        'learning_rate': self.optimizer.param_groups[0]['lr']
                    })
        
        total_time = time.time() - since
        print(f"\nTraining complete in {total_time//60:.0f}m {total_time%60:.0f}s")
        print(f"Best validation accuracy: {self.best_val_acc:5.2f}%")
        
        return self.best_val_acc


def main():
    """Main training function."""
    
    # Configuration
    config = {
        'batch_size': 8,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'num_epochs': 50,
        'accum_steps': 4,  # Gradient accumulation
        'val_every': 2,    # Validate every N epochs
        'early_patience': 4,
        'num_frames': 64,
        'num_workers': 8,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'balance' : 'oversample',               # 'none' | 'oversample' | 'undersample'
        'undersample_max_per_class': None,   # e.g., 200 to cap each class, or None to use min class count
    }
    
    # Paths - Update these to match your setup
    root_dir = {
        'word': 'C:/Users/John/Desktop/Archive/wlasl-complete/videos',
        'pose': 'C:/Users/John/Desktop/PoseData_100_npy_preprocessed_FIXED'
    }
    split_file = "D:/Downloads/restaurant_cafe.wlasl.json"
    
    
    # Create label mapping
    with open(split_file, "r") as fp:
        
        label_map = build_label_map(split_file)
        num_classes = len(label_map)
        print(f"Number of classes: {num_classes}")

    
    print(f"Number of classes: {num_classes}")
    
    
    wandb.init(project="sign-language-multimodal", config=config)

    # Create data loaders
    dataloaders = get_dataloaders(
    root_dir, split_file, config['batch_size'],
    config['num_workers'], config['num_frames'], label_map,
    balance=config.get('balance', 'oversample'),
    undersample_max_per_class=config.get('undersample_max_per_class', None),
)
    
    # Create model
    device = torch.device(config['device'])
    
    # Load I3D model
    i3d = InceptionI3d(2000, in_channels=3)
    i3d.load_state_dict(torch.load('i3d_2000.pt'))
    feature_extractor = I3DFeatureExtractor(i3d)
    
    
    
    model = ImprovedSignLanguageModel(
        i3d_feature_extractor=feature_extractor,
        num_classes=num_classes,
        pose_feature_dim=512,
       video_feature_dim=1024
    )
    
    # Use DataParallel if multiple GPUs available
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    
    model = model.to(device)
    
    # Create trainer
    trainer = MultiModalTrainer(
        model=model,
        dataloaders=dataloaders,
        device=device,
        config=config
    )
    
    # Start training
    print(f"Starting training on {device}...")
    best_acc = trainer.train()
    
    print(f"Training completed with best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()