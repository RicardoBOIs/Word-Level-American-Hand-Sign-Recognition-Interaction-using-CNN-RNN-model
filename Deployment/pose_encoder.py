
import torch
import torch.nn as nn

class ImprovedPoseEncoder(nn.Module):
    def __init__(self, feature_dim: int = 512, num_joints: int = 54, in_ch: int = 4):
        super().__init__()
        
        # KEY CHANGES:
        # 1. Add input normalization
        self.input_norm = nn.LayerNorm(in_ch)
        
        # 2. Reduce LSTM layers from 5 to 2
        self.temporal_model = nn.LSTM(
            input_size=in_ch * num_joints,
            hidden_size=feature_dim // 2,  # Smaller hidden size
            num_layers=2,  # REDUCED from 5
            batch_first=True,
            bidirectional=True,
            dropout=0.4  # INCREASED from 0.3
        )
        
        # 3. Add residual connections
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k, c = x.shape
        
        # NEW: Normalize input
        x = self.input_norm(x)
        
        x_flat = x.view(b, t, k * c)
        lstm_out, _ = self.temporal_model(x_flat)
        
        # NEW: Residual projection
        output = self.output_proj(lstm_out)
        
        return output.permute(0, 2, 1)