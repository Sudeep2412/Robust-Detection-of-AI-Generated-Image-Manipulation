import torch
import torch.nn as nn
from .spatial_branch import SpatialBranch
from .frequency_branch import FrequencyBranch
from .fusion import DynamicCrossAttentionFusion

class DualBranchDeepfakeDetector(nn.Module):
    def __init__(self, pretrained_spatial='vit_base_patch16_224', mask_prob=0.3):
        super(DualBranchDeepfakeDetector, self).__init__()
        
        self.spatial_branch = SpatialBranch(model_name=pretrained_spatial, pretrained=True)
        spatial_dim = self.spatial_branch.feature_dim
        
        self.frequency_branch = FrequencyBranch(in_channels=3, embed_dim=spatial_dim, mask_prob=mask_prob)
        freq_dim = spatial_dim
        
        self.fusion = DynamicCrossAttentionFusion(spatial_dim=spatial_dim, freq_dim=freq_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1) # Binary classification output (Real vs Fake)
        )
        
    def forward(self, x):
        spatial_feats = self.spatial_branch(x)
        freq_feats = self.frequency_branch(x)
        
        fused_feats = self.fusion(spatial_feats, freq_feats)
        logits = self.classifier(fused_feats)
        return logits.squeeze(-1) # Output shape: (B,)
