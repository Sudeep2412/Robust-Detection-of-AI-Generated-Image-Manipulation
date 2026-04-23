import torch
import torch.nn as nn
import timm

class SpatialBranch(nn.Module):
    """
    Adaptive Structural Mining based on a pre-trained ViT.
    Returns dense feature representations that capture the structural inconsistencies.
    """
    def __init__(self, model_name='vit_base_patch16_224', pretrained=True):
        super(SpatialBranch, self).__init__()
        # Load a pre-trained Vision Transformer
        # We set num_classes=0 to bypass the classifier head
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.backbone.num_features
        
        # MASSIVE SPEEDUP: Freeze the first 9 Transformer Blocks
        # We only need to compute gradients for the final blocks to learn spatial structural anomalies.
        for name, param in self.backbone.named_parameters():
            if 'blocks' in name:
                try:
                    block_idx = int(name.split('.')[1])
                    if block_idx < 9:  # Freeze blocks 0 through 8
                        param.requires_grad = False
                except ValueError:
                    pass
            elif 'patch_embed' in name or 'cls_token' in name or 'pos_embed' in name:
                param.requires_grad = False
        
    def forward(self, x):
        # Extract features from the backbone
        # We intercept the forward_features to get the unpooled sequence
        features = self.backbone.forward_features(x)
        # For ViT, features typically have shape (B, N, C), where N is sequence length.
        # We keep the sequence for cross-attention fusion.
        return features
