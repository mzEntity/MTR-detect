"""Reconstruct masked features with a Transformer or linear interpolation."""

import torch
from torch import nn


class InterpolationPredictor(nn.Module):
    """Interpolate between visible neighbours, or extrapolate from the nearest pair."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, tokens, mask):
        if tokens.ndim != 3 or tokens.size(-1) != self.dim:
            raise ValueError(f"Expected tokens [B,T,{self.dim}], got {tuple(tokens.shape)}")
        if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean mask [B,T] with True at masked frames")
        if mask.device != tokens.device:
            raise ValueError("Mask and tokens must be on the same device")
        batch, frames, dim = tokens.shape
        if frames == 0:
            raise ValueError("Expected at least one temporal position")
        if batch == 0:
            return tokens.clone()
        counts = (~mask).sum(dim=1, keepdim=True)
        if (counts == 0).any():
            raise ValueError("Interpolation requires at least one visible frame per video")

        positions = torch.arange(frames, device=tokens.device).expand(batch, -1).contiguous()
        visible = positions.masked_fill(mask, frames).sort(dim=1).values
        insertion = torch.searchsorted(visible, positions)
        # Interior: surrounding pair. Edges: first/last two visible positions.
        # One visible position: both anchors coincide, giving constant extension.
        left_rank = torch.minimum((insertion - 1).clamp_min(0), (counts - 2).clamp_min(0))
        right_rank = torch.minimum(left_rank + 1, counts - 1)
        left = visible.gather(1, left_rank)
        right = visible.gather(1, right_rank)
        start = tokens.gather(1, left.unsqueeze(-1).expand(-1, -1, dim))
        end = tokens.gather(1, right.unsqueeze(-1).expand(-1, -1, dim))
        weight = ((positions - left).to(tokens.dtype)
                  / (right - left).clamp_min(1).to(tokens.dtype)).unsqueeze(-1)
        prediction = start + weight * (end - start)
        return torch.where(mask.unsqueeze(-1), prediction, tokens)


def build_predictor(config):
    """Missing type preserves compatibility with existing Transformer checkpoints."""
    options = dict(config)
    kind = options.pop("type", "transformer")
    if kind == "transformer":
        return MaskTemporalPredictor(**options)
    if kind == "interpolation":
        return InterpolationPredictor(dim=options["dim"])
    raise ValueError(f"Unknown predictor type: {kind!r}; choose transformer or interpolation")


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
