"""Sample temporal masks for batches of DINO frame features."""

import math

import torch


class TemporalMaskSampler:
    def __init__(self, num_frames, strategies):
        if type(num_frames) is not int or num_frames < 2:
            raise ValueError("num_frames must be an integer >= 2")
        self.num_frames = num_frames
        self.strategies = []
        weights = []
        for entry in strategies:
            name = entry["name"]
            fields = {"name", "mask_ratio", "weight"}
            if name == "edge_block":
                fields.add("side")
            elif name == "uniform_random":
                fields.add("base_size")
            elif name not in {"middle_block", "block", "random"}:
                raise ValueError(f"Unknown mask strategy: {name}")
            if set(entry) != fields:
                raise ValueError(f"{name} requires fields {sorted(fields)}")

            ratio = float(entry["mask_ratio"])
            weight = float(entry["weight"])
            if not 0 < ratio < 1 or not math.isfinite(weight) or weight < 0:
                raise ValueError("Expected 0 < mask_ratio < 1 and finite nonnegative weight")
            count = round(num_frames * ratio)
            if not 1 <= count < num_frames:
                raise ValueError("Rounded mask count must leave masked and visible frames")
            if name == "middle_block" and count > num_frames - 2:
                raise ValueError("middle_block requires visible frames on both sides")
            if name == "edge_block" and entry["side"] not in {"start", "end", "both"}:
                raise ValueError("side must be start, end or both")
            if name == "uniform_random":
                base = entry["base_size"]
                if type(base) is not int or base < 1 or num_frames % base or count % base:
                    raise ValueError("base_size must divide num_frames and the masked frame count")
            if weight > 0:
                self.strategies.append((dict(entry), count))
                weights.append(weight)
        total = sum(weights)
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Mask weights must have a finite positive sum")
        self.weights = torch.tensor([w / total for w in weights], dtype=torch.float64)

    def __call__(self, tokens, generator):
        """Return [B,T] bool on tokens.device. True marks a reconstruction target."""
        if tokens.ndim != 3 or tokens.size(1) != self.num_frames:
            raise ValueError(f"Expected tokens [B,{self.num_frames},D]")
        batch, frames = tokens.shape[:2]
        device = tokens.device
        mask = torch.zeros(batch, frames, dtype=torch.bool, device=device)
        if batch == 0:
            return mask
        choices = torch.multinomial(
            self.weights.to(device), batch, replacement=True, generator=generator,
        )
        positions = torch.arange(frames, device=device)
        for index, (entry, count) in enumerate(self.strategies):
            rows = (choices == index).nonzero(as_tuple=True)[0]
            size = rows.numel()
            if size == 0:
                continue
            name = entry["name"]
            if name in {"random", "uniform_random"}:
                base = entry["base_size"] if name == "uniform_random" else 1
                units = count // base
                # Compress each block to one slot; expand sorted slots back to
                # disjoint blocks. Adjacent blocks can form one longer run.
                slots = frames - (base - 1) * units
                weights = torch.ones(size, slots, device=device)
                selected = torch.multinomial(weights, units, replacement=False, generator=generator)
                starts = selected.sort(dim=1).values + (base - 1) * positions[:units]
                indices = (starts.unsqueeze(-1) + positions[:base]).reshape(size, count)
                mask[rows[:, None], indices] = True
            else:
                if name == "edge_block":
                    side = entry["side"]
                    if side == "both":
                        starts = torch.randint(2, (size,), device=device, generator=generator) * (frames - count)
                    else:
                        starts = torch.full((size,), 0 if side == "start" else frames - count, device=device)
                else:
                    low, high = (1, frames - count) if name == "middle_block" else (0, frames - count + 1)
                    starts = torch.randint(low, high, (size,), device=device, generator=generator)
                mask[rows] = (positions >= starts[:, None]) & (positions < starts[:, None] + count)
        return mask


if __name__ == "__main__":
    tokens = torch.zeros(5, 8, 1024)
    generator = torch.Generator(device=tokens.device).manual_seed(42)
    sampler = TemporalMaskSampler(num_frames=8, strategies=[
        dict(name="edge_block", weight=2, mask_ratio=0.5, side="both"),
        dict(name="middle_block", weight=3, mask_ratio=0.5),
        dict(name="uniform_random", weight=0, mask_ratio=0.5, base_size=1),
    ])
    mask = sampler(tokens, generator)
    print("input tokens:", tuple(tokens.shape))
    print("output mask:", tuple(mask.shape), mask.dtype, mask.device)
    print(mask)
    print("masked frames per video:", mask.sum(dim=1))
