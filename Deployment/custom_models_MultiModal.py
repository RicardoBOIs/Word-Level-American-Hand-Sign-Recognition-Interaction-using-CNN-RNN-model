# In custom_models_MultiModal.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# Import your new PoseEncoder
from pose_encoder import ImprovedPoseEncoder 

# --- Base modules (Unchanged) ---
class I3DFeatureExtractor(nn.Module):
    def __init__(self, i3d_model):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            OrderedDict((k, i3d_model._modules[k])
                        for k in list(i3d_model.end_points.keys()))
        )

    
    def forward(self, x):
        return self.feature_extractor(x)

class I3DLSTMHead(nn.Module):
    def __init__(self, feat_dim, hidden_size, layers, dropout, bidirectional, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * (2 if bidirectional else 1)),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)
        )
    def forward(self, seq_btc):
        lstm_out, _ = self.lstm(seq_btc)
        vid_repr = lstm_out.mean(dim=1)
        return self.classifier(vid_repr)

class GatedFusion(nn.Module):
    """
    A Gated Fusion module to learn a dynamic weighting between two feature streams.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.gate_layer = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.Sigmoid()
        )

    def forward(self, stream1, stream2):
        concatenated = torch.cat((stream1, stream2), dim=-1)
        gate_values = self.gate_layer(concatenated)
        fused_output = (stream1 * gate_values) + (stream2 * (1 - gate_values))
        return fused_output


class ImprovedSignLanguageModel(nn.Module):
    def __init__(self, i3d_feature_extractor, num_classes, 
                 pose_feature_dim=512, video_feature_dim=1024):
        super().__init__()
        
        self.feature_extractor = i3d_feature_extractor
        
        # KEY CHANGE 1: Use improved pose encoder
        self.pose_encoder = ImprovedPoseEncoder(feature_dim=pose_feature_dim)
        
        # KEY CHANGE 2: Different dimensions for fusion
        fusion_dim = 512  # Common fusion dimension
        self.fusion_dim = fusion_dim
        self.video_proj = nn.Linear(video_feature_dim, fusion_dim)
        self.pose_proj = nn.Linear(pose_feature_dim, fusion_dim)
        
        # KEY CHANGE 3: Enhanced fusion
        self.fusion = ImprovedGatedFusion(input_dim=fusion_dim)
        
        # KEY CHANGE 4: Smaller LSTM head
        self.lstm_head = I3DLSTMHead(
            feat_dim=fusion_dim,
            hidden_size=256,  # REDUCED from 512
            layers=2,
            dropout=0.4,
            bidirectional=True,
            num_classes=num_classes
        )
        
        # KEY CHANGE 5: Multiple auxiliary heads
        self.pose_aux_head = nn.Sequential(
            nn.LayerNorm(pose_feature_dim),
            nn.Dropout(0.4),
            nn.Linear(pose_feature_dim, pose_feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(pose_feature_dim // 2, num_classes)
        )
        
        # NEW: Video-only auxiliary head
        self.video_aux_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(0.4),
            nn.Linear(fusion_dim, num_classes)
        )
        self.v_ln = nn.LayerNorm(self.fusion_dim)  
        self.p_ln = nn.LayerNorm(self.fusion_dim)
        self.moddrop_p = 0.15
        
  
    def forward(self, video, pose):
        """
        video: (B, C, T, H, W)
        pose:  recommended (B, T, K, Ck) where Ck includes x,y,(z),confidence
            If your pose shape differs, see confidence extraction below.
        Returns:
            main_output, pose_aux, video_aux
        """
        # 1) Video backbone -> keep TIME axis, pool only spatial dims
        v = self.feature_extractor(video)       # (B, Cv, T, H', W') or (B, Cv, T) depending on backbone
        if v.dim() == 5:
            v = v.mean(dim=[3, 4])              # (B, Cv, T)
        elif v.dim() == 3:
            pass                                # already (B, Cv, T)
        else:
            raise RuntimeError(f"Unexpected video feature shape: {v.shape}")

        # 2) Pose encoder -> temporal features (B, Cp, T) expected from your pose_encoder
        p = self.pose_encoder(pose)             # (B, Cp, T)

        # 3) Align time lengths
        if v.shape[-1] != p.shape[-1]:
            v = F.interpolate(v, size=p.shape[-1], mode='linear', align_corners=False)

        # 4) Project to fusion dim (expect (B,T,D))
        # If your projections expect (B, D_in) -> (B, D_out), permute first.
        v_proj = self.video_proj(v.permute(0, 2, 1))   # (B, T, D)
        p_proj = self.pose_proj(p.permute(0, 2, 1))    # (B, T, D)

        # 5) Per-stream LayerNorm stabilize scales
        v_proj = self.v_ln(v_proj)
        p_proj = self.p_ln(p_proj)

        # 6) Confidence-aware pose scaling (down-weight bad frames)
        # Try to extract per-frame confidence from raw pose tensor if available
        conf = None
        if pose is not None and pose.dim() >= 4:
            # common layouts: (B,T,K,3/4) or (B,T,K,5) where last channel = confidence
            if pose.shape[-1] >= 4:
                conf = pose[..., 3]                         # (B, T, K)
            elif pose.shape[-1] == 3:
                conf = None  # no explicit conf channel
        if conf is not None:
            conf = conf.mean(dim=2, keepdim=False)          # (B, T)
            conf = conf.clamp_(0, 1).unsqueeze(-1)          # (B, T, 1)
            p_proj = p_proj * conf                          # confidence-weighted pose

        # 7) Modality dropout (training only)
        if self.training:
            if torch.rand(1).item() < self.moddrop_p:
                v_proj = v_proj * 0
            if torch.rand(1).item() < self.moddrop_p:
                p_proj = p_proj * 0

        # 8) Auxiliary heads (keep your existing heads)
        # Use simple global average over time for aux
        pose_aux = None
        video_aux = None
        if hasattr(self, "pose_aux_head") and self.pose_aux_head is not None:
            pose_aux = self.pose_aux_head(p_proj.mean(dim=1))
        if hasattr(self, "video_aux_head") and self.video_aux_head is not None:
            video_aux = self.video_aux_head(v_proj.mean(dim=1))

        # 9) Fusion then main head
        fused_features = self.fusion(v_proj, p_proj)        # (B, T, D)
        main_output = self.lstm_head(fused_features)        # or your main head

        return main_output, pose_aux, video_aux
   



class ImprovedGatedFusion(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.stream1_proj = nn.Linear(input_dim, input_dim)
        self.stream2_proj = nn.Linear(input_dim, input_dim)
        self.gate_layer = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid(),          # single sigmoid
        )

    def forward(self, stream1, stream2):
        """
        stream1, stream2: (B, T, D)
        """
        s1 = self.stream1_proj(stream1)
        s2 = self.stream2_proj(stream2)
        g  = self.gate_layer(torch.cat([s1, s2], dim=-1))  # (B, T, D) in [0,1]

        fused = s1 * g + s2 * (1.0 - g)
        fused = fused + 0.1 * (s1 + s2)  # tiny residual for stability
        return fused

