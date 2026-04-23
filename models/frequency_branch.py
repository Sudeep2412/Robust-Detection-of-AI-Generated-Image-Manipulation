import torch
import torch.nn as nn
import torch.nn.functional as F

class DWT2D(nn.Module):
    """
    Differentiable 2D Discrete Wavelet Transform using Haar wavelets.
    """
    def __init__(self):
        super(DWT2D, self).__init__()
        # Haar wavelet filters
        ll = torch.tensor([[1., 1.], [1., 1.]]) / 2.0
        lh = torch.tensor([[-1., -1.], [1., 1.]]) / 2.0
        hl = torch.tensor([[-1., 1.], [-1., 1.]]) / 2.0
        hh = torch.tensor([[1., -1.], [-1., 1.]]) / 2.0
        
        # Shape: (4, 1, 2, 2)
        self.filters = nn.Parameter(torch.stack([ll, lh, hl, hh]).unsqueeze(1), requires_grad=False)
        
    def forward(self, x):
        B, C, H, W = x.shape
        # Process each channel independently
        x = x.view(B * C, 1, H, W)
        out = F.conv2d(x, self.filters, stride=2, padding=0)
        out = out.view(B, C, 4, H // 2, W // 2)
        # Output shape: B, C, 4, H/2, W/2  (4 subbands: LL, LH, HL, HH)
        return out

class FrequencyBranch(nn.Module):
    def __init__(self, in_channels=3, embed_dim=768, mask_prob=0.3):
        super(FrequencyBranch, self).__init__()
        self.dwt = DWT2D()
        self.mask_prob = mask_prob
        
        # After DWT, we have 4 subbands * in_channels.
        self.subband_conv = nn.Conv2d(in_channels * 4, embed_dim, kernel_size=3, stride=2, padding=1)
        
        # Consistency-Driven Frequency Debiasing: a learnable channel-wise attention
        self.debias_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, embed_dim // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim // 4, embed_dim, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        # 1. Differentiable Wavelet Transform
        out_dwt = self.dwt(x) # B, C, 4, H/2, W/2
        
        # Reshape to combine C and 4 subbands
        out_dwt = out_dwt.view(B, C * 4, H // 2, W // 2)
        
        # 2. Extract deep frequency features
        freq_feats = self.subband_conv(out_dwt) # B, embed_dim, H/4, W/4
        
        # 3. Consistency-Driven Debiasing (Channel Attention)
        attn_weights = self.debias_attention(freq_feats)
        freq_feats = freq_feats * attn_weights
        
        # 4. Masked Frequency Representation (Randomly drop channels during training)
        if self.training and self.mask_prob > 0.0:
            mask = torch.rand(B, freq_feats.size(1), 1, 1, device=x.device) > self.mask_prob
            freq_feats = freq_feats * mask.float()
            
        # Flatten temporal/spatial dimension to act as a sequence for cross-attention later
        # Shape: B, embed_dim, (H/4 * W/4)
        freq_feats = freq_feats.flatten(2).transpose(1, 2) # B, N_freq, embed_dim
        
        return freq_feats
