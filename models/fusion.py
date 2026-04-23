import torch
import torch.nn as nn

class DynamicCrossAttentionFusion(nn.Module):
    def __init__(self, spatial_dim=768, freq_dim=768, num_heads=8):
        super(DynamicCrossAttentionFusion, self).__init__()
        # We use frequency features as Queries, and spatial features as Keys/Values
        # This dynamically extracts relevant structural features guided by frequency artifacts
        self.cross_attn = nn.MultiheadAttention(embed_dim=spatial_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(spatial_dim)
        
        # Also compute the opposite: spatial as Queries, freq as Keys/Values
        self.cross_attn_rev = nn.MultiheadAttention(embed_dim=freq_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(freq_dim)
        
        self.fc_q = nn.Linear(freq_dim, spatial_dim) if freq_dim != spatial_dim else nn.Identity()
        self.fc_q_rev = nn.Linear(spatial_dim, freq_dim) if spatial_dim != freq_dim else nn.Identity()

        self.out_proj = nn.Linear(spatial_dim + freq_dim, spatial_dim)

    def forward(self, spatial_feats, freq_feats):
        # spatial_feats: B, N_s, spatial_dim
        # freq_feats: B, N_f, freq_dim
        
        # Query: Freq, Key/Value: Spatial
        q_f = self.fc_q(freq_feats)
        attn_out1, _ = self.cross_attn(query=q_f, key=spatial_feats, value=spatial_feats)
        fused_freq = self.norm1(q_f + attn_out1) # B, N_f, spatial_dim
        
        # Query: Spatial, Key/Value: Freq
        q_s = self.fc_q_rev(spatial_feats)
        attn_out2, _ = self.cross_attn_rev(query=q_s, key=freq_feats, value=freq_feats)
        fused_spatial = self.norm2(q_s + attn_out2) # B, N_s, freq_dim

        # Global average pool both fused representations
        pooled_fused_freq = fused_freq.mean(dim=1) # B, spatial_dim
        pooled_fused_spatial = fused_spatial.mean(dim=1) # B, freq_dim
        
        # Final combination
        combined = torch.cat([pooled_fused_spatial, pooled_fused_freq], dim=-1)
        out = self.out_proj(combined)
        return out
