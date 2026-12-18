"""Read original videos under split/{real,fake}/source/."""

from contextlib import closing
import math
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .cached import SPLITS


class AIGVDBenchVideoDataset(Dataset):
    def __init__(self, root, split, sources, *, sampling_fps, num_frames, resize):
        self.sampling_fps = sampling_fps
        self.num_frames = num_frames
        self.root = Path(root).expanduser()
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        directory = self.root / split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        if sources is not None and not isinstance(sources, list):
            raise ValueError("sources must be a list or null")
        requested = None if sources is None else set(sources)
        found = set()
        self.paths = []
        extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
        for category in ("real", "fake"):
            for source in sorted((directory / category).glob("*")):
                if not source.is_dir() or (requested is not None and source.name not in requested):
                    continue
                paths = sorted(p.relative_to(self.root) for p in source.rglob("*")
                               if p.suffix.lower() in extensions and p.is_file())
                if paths:
                    found.add(source.name)
                    self.paths.extend(paths)
        if requested and requested - found:
            raise ValueError(f"No videos in {split} for sources {sorted(requested - found)}")
        if not self.paths:
            raise ValueError(f"No matching videos in {directory}")
        self.transform = transforms.Compose([
            transforms.ToTensor(), transforms.Resize(resize, antialias=True),
            transforms.CenterCrop(resize),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        relative = self.paths[index]
        try:
            with closing(imageio.get_reader(str(self.root / relative), format="ffmpeg")) as reader:
                fps = float(reader.get_meta_data()["fps"])
                count = reader.count_frames()
                if not math.isfinite(fps) or fps <= 0 or count < 1:
                    raise ValueError(f"Invalid frame metadata: fps={fps}, num_frames={count}")
                indices = [min(count - 1, round(i * fps / self.sampling_fps))
                           for i in range(self.num_frames)]
                decoded = {i: self.transform(Image.fromarray(reader.get_data(i)).convert("RGB"))
                           for i in sorted(set(indices))}
            frames = torch.stack([decoded[i] for i in indices])
        except Exception as exc:
            return None, relative.as_posix(), f"{type(exc).__name__}: {exc}"
        entry = dict(video=relative.as_posix(), id=relative.with_suffix("").as_posix(),
                     source=relative.parts[2], label=int(relative.parts[1] == "fake"),
                     fps=fps, num_frames=count)
        return frames, entry, None
