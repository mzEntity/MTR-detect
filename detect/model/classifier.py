"""Video-level classification from masked prediction residuals."""

import torch
from torch import nn


def pool_masked_residuals(prediction, tokens, mask):
    """Concatenate signed mean and absolute mean residuals over masked frames."""
    if tokens.ndim != 3 or prediction.shape != tokens.shape:
        raise ValueError("Expected matching prediction and token tensors [B,T,D]")
    if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask [B,T]")
    residual = prediction - tokens.detach()
    weights = mask.float().unsqueeze(-1)
    counts = weights.sum(dim=1).clamp_min(1)
    signed_mean = (residual * weights).sum(dim=1) / counts
    absolute_mean = (residual.abs() * weights).sum(dim=1) / counts
    return torch.cat((signed_mean, absolute_mean), dim=-1)


class BinaryClassificationHead(nn.Sequential):
    def __init__(self, input_dim, hidden_dim, dropout, output_dim):
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )


if __name__ == "__main__":
    classifier = BinaryClassificationHead(
        input_dim=2048, hidden_dim=512, dropout=0.1, output_dim=2,
    ).eval()
    tokens = torch.randn(2, 8, 1024)
    prediction = torch.randn_like(tokens)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 2:6] = True
    with torch.inference_mode():
        features = pool_masked_residuals(prediction, tokens, mask)
        logits = classifier(features)
        prob_fake = logits.softmax(dim=-1)[:, 1]
    print(classifier)
    print("pooling inputs: predictions", tuple(prediction.shape),
          "tokens", tuple(tokens.shape), "mask", tuple(mask.shape))
    print("classifier input:", tuple(features.shape))
    print("output logits [real, fake]:", tuple(logits.shape))
    print("fake probability per video:", tuple(prob_fake.shape))
