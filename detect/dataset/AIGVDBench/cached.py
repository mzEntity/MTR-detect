"""Load per-video DINO, V-JEPA or I-JEPA features from the AIGVDBench cache."""

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset


CACHE_SUFFIX = ".dino.pt"
SPLITS = ("train", "val", "test")


class AIGVDBenchDataset(Dataset):
    """Index split/{real,fake}/source/video.ext{cache_suffix} and load tokens on demand."""

    def __init__(self, split, sources, root, cache_suffix=CACHE_SUFFIX):
        if cache_suffix not in {".dino.pt", ".vjepa.pt", ".ijepa.pt"}:
            raise ValueError(f"Unsupported feature cache suffix: {cache_suffix}")
        self.cache_suffix = cache_suffix
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}. Choose from {SPLITS}.")
        self.root = Path(root)
        self.split = split
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")

        if isinstance(sources, str):
            sources = [sources]
        requested = None if sources is None else set(sources)
        self.paths = []
        self.source_counts = Counter()
        self.label_counts = Counter()
        available = set()
        for label, category in enumerate(("real", "fake")):
            category_dir = split_dir / category
            if not category_dir.is_dir():
                continue
            for source_dir in sorted(category_dir.iterdir()):
                if not source_dir.is_dir():
                    continue
                source = source_dir.name
                available.add(source)
                if requested is not None and source not in requested:
                    continue
                paths = sorted(source_dir.rglob(f"*{self.cache_suffix}"))
                if paths:
                    self.paths.extend(paths)
                    self.source_counts[source] += len(paths)
                    self.label_counts[label] += len(paths)

        if requested is not None and requested - self.source_counts.keys():
            missing = sorted(requested - self.source_counts.keys())
            raise ValueError(
                f"No features for sources {missing} in {split_dir}. "
                f"Source directories: {sorted(available)}"
            )
        if not self.paths:
            raise ValueError(f"No matching *{self.cache_suffix} files in {split_dir}")
        self.paths.sort()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        relative = path.relative_to(self.root)
        split, category, source = relative.parts[:3]
        video = relative.as_posix().removesuffix(self.cache_suffix)
        label = int(category == "fake")
        uid = Path(video).with_suffix("").as_posix()
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            entry = payload["entry"]
            expected = dict(id=uid, video=video, source=source, label=label)
            for key, value in expected.items():
                if entry[key] != value:
                    raise ValueError(f"{key}: expected {value!r}, got {entry[key]!r}")
            tokens = payload["tokens"]
            if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2:
                raise ValueError("Expected a [T, D] feature tensor")
            if tokens.dtype != torch.float32 or not tokens.numel() or not torch.isfinite(tokens).all():
                raise ValueError("Expected nonempty, finite float32 features")
            return dict(
                **expected, split=split, feature_path=str(path), tokens=tokens,
                fps=float(entry["fps"]), num_frames=int(entry["num_frames"]),
            )
        except Exception as exc:
            raise RuntimeError(f"Invalid feature cache file {path}: {exc}") from exc


if __name__ == "__main__":
    root = "/mnt/DataServer/MengzhanData/AIGVDBench-headfixedfps8-shortsizecentercrop-224x224-dinov3"
    split = "train"
    sources = ["real", "T2V_Open-Sora"]
    dataset = AIGVDBenchDataset(root=root, split=split, sources=sources)
    print(f"root={dataset.root}\nsplit={dataset.split}\nsamples={len(dataset)}")
    print(f"labels: real(0)={dataset.label_counts[0]}, fake(1)={dataset.label_counts[1]}")
    print("samples per source:")
    for source, count in sorted(dataset.source_counts.items()):
        print(f"  {source}: {count}")
    print("first samples:")
    for index in range(min(5, len(dataset))):
        sample = dataset[index]
        tokens = sample["tokens"]
        print(
            f"[{index}] file={sample['feature_path']} id={sample['id']} "
            f"source={sample['source']} split={sample['split']} label={sample['label']} "
            f"shape={tuple(tokens.shape)} dtype={tokens.dtype} "
            f"video_frames={sample['num_frames']} fps={sample['fps']}"
        )
