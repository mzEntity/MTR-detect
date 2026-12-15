"""Reconstruct masked DINO frame features using temporal context."""

import torch
from torch import nn


class MaskTemporalPredictor(nn.Module):
    def __init__(self, dim, *, hidden_dim, num_layers, nhead, max_frames, dropout):
        super().__init__()
        self.dim = dim
        self.max_frames = max_frames
        self.input_proj = nn.Identity() if dim == hidden_dim else nn.Linear(dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.empty(1, max_frames, hidden_dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_proj = nn.Identity() if dim == hidden_dim else nn.Linear(hidden_dim, dim)

    def forward(self, tokens, mask):
        """Map tokens [B,T,D] and a boolean mask [B,T] to predictions [B,T,D]."""
        if tokens.ndim != 3 or tokens.size(-1) != self.dim:
            raise ValueError(f"Expected tokens [B,T,{self.dim}], got {tuple(tokens.shape)}")
        if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean mask [B,T] with True at masked frames")
        frames = tokens.size(1)
        if frames > self.max_frames:
            raise ValueError(f"{frames} frames exceed positional capacity {self.max_frames}")
        visible_features = self.input_proj(tokens)
        sequence = torch.where(mask.unsqueeze(-1), self.mask_token, visible_features)
        encoded = self.encoder(sequence + self.pos_emb[:, :frames])
        return self.out_proj(encoded)


if __name__ == "__main__":
    predictor = MaskTemporalPredictor(
        dim=1024, hidden_dim=1024, num_layers=4, nhead=8, max_frames=16, dropout=0.1,
    ).eval()
    tokens = torch.randn(2, 8, 1024)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 2:6] = True
    with torch.inference_mode():
        prediction = predictor(tokens, mask)
    print(predictor)
    print("learnable mask token:", tuple(predictor.mask_token.shape))
    print("learnable position embeddings:", tuple(predictor.pos_emb.shape))
    print("input tokens:", tuple(tokens.shape), "input mask:", tuple(mask.shape))
    print("output predictions:", tuple(prediction.shape))
