"""Extract frozen V-JEPA 2 video features, spatially pooled per tubelet."""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel

from ..dataset.AIGVDBench.video import AIGVDBenchVideoDataset
from ..utils.logging_utils import event_logger


def atomic_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if path.suffix == ".json":
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_cache(options, root, model_dir, use_amp):
    for key in ("num_frames", "resize"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"extract.{key} must be a positive integer")
    sampling_fps = options["sampling_fps"]
    if (type(sampling_fps) not in (int, float)
            or not math.isfinite(sampling_fps) or sampling_fps <= 0):
        raise ValueError("extract.sampling_fps must be a finite positive number")
    config_path = model_dir / "config.json"
    model_config = json.loads(config_path.read_text())
    if model_config["model_type"] != "vjepa2":
        raise ValueError(f"Expected a V-JEPA 2 in {model_dir}")
    tubelet = model_config["tubelet_size"]
    patch = model_config["patch_size"]
    if options["num_frames"] % tubelet:
        raise ValueError(f"extract.num_frames must be divisible by tubelet_size={tubelet}")
    if options["resize"] % patch:
        raise ValueError(f"extract.resize must be divisible by patch_size={patch}")
    index = model_dir / "model.safetensors.index.json"
    names = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
             if index.exists() else ["model.safetensors"])
    model = dict(backend="huggingface", config_sha256=sha256(config_path),
                 weights=[dict(name=name, sha256=sha256(model_dir / name)) for name in names])
    spec = dict(version=1, model=model, feature="encoder_spatial_mean_per_tubelet", dim=model_config["hidden_size"],
                num_frames=options["num_frames"], resize=options["resize"],
                tubelet_size=tubelet, output_frames=options["num_frames"] // tubelet,
                frame_sampling="head_fixed_fps", sampling_fps=float(sampling_fps),
                short_video="repeat_last", resolution_strategy="shorter_side_center_crop",
                preprocessing="jepa_rgb_shorter_side_center_crop_antialias_imagenet_v1",
                amp=use_amp, amp_dtype="float16" if use_amp else None,
                dataset_revision=str(options["revision"]))
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    with (root / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["signature"] != signature or saved["spec"] != spec:
                raise ValueError(f"Incompatible features in {root}; select a matching or new cache")
        else:
            atomic_save(manifest, dict(signature=signature, spec=spec))
    return signature, spec["dim"], spec["output_frames"]


def validate_cached(path, relative, signature, dim, num_frames):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    entry, tokens = payload["entry"], payload["tokens"]
    expected = dict(video=relative.as_posix(), id=relative.with_suffix("").as_posix(),
                    source=relative.parts[2], label=int(relative.parts[1] == "fake"))
    if (payload["signature"] != signature or any(entry[k] != v for k, v in expected.items())
            or not entry["fps"] > 0 or not entry["num_frames"] > 0
            or tokens.shape != (num_frames, dim) or tokens.dtype != torch.float32 or not tokens.isfinite().all()):
        raise ValueError(f"Invalid cached V-JEPA 2 features: {path}")


def pool_video_features(hidden, output_frames, spatial_tokens, dim):
    """Pool only spatial patches; preserve the encoder's temporal tubelet axis."""
    if hidden.ndim != 3 or hidden.shape[1:] != (output_frames * spatial_tokens, dim):
        raise ValueError(f"Unexpected V-JEPA 2 encoder shape: {tuple(hidden.shape)}")
    return hidden.float().reshape(hidden.size(0), output_frames, spatial_tokens, dim).mean(dim=2)


def collate_videos(samples):
    return samples


@torch.inference_mode()
def extract(cfg, device, rank, world, logger):
    options = cfg["extract"]
    root = Path(options["output_dir"]).expanduser()
    model_dir = Path(options["model_dir"]).expanduser()
    use_amp = options["amp"]
    if use_amp and device.type != "cuda":
        raise ValueError("CPU extraction requires extract.amp=false")
    signature, dim, output_frames = prepare_cache(options, root, model_dir, use_amp)
    model = None
    failures = []

    def encode(frames):
        inputs = torch.stack(frames).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            hidden = model(pixel_values_videos=inputs, skip_predictor=True).last_hidden_state
        return pool_video_features(
            hidden, output_frames, (options["resize"] // model.config.patch_size) ** 2, dim,
        ).cpu()

    splits = options["sources"]
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("extract.sources requires train, val and test (use [] to skip)")
    for split, sources in splits.items():
        if sources == []:
            continue
        dataset = AIGVDBenchVideoDataset(
            options["video_root"], split, sources,
            sampling_fps=options["sampling_fps"], num_frames=options["num_frames"],
            resize=options["resize"],
        )
        pending = []
        local = range(rank, len(dataset), world)
        for i in tqdm(local, desc=f"Check {split}", unit="video", disable=rank != 0):
            relative = dataset.paths[i]
            path = root / (relative.as_posix() + ".vjepa.pt")
            if path.exists() and not options["overwrite"]:
                validate_cached(path, relative, signature, dim, output_frames)
            else:
                pending.append(i)
        if pending and model is None:
            model = AutoModel.from_pretrained(str(model_dir), local_files_only=True,
                                              use_safetensors=True, crop_size=options["resize"],
                                              image_size=options["resize"]).to(device).eval()
            model.requires_grad_(False)
        loader = DataLoader(dataset, sampler=pending, batch_size=options["batch_size"],
                            num_workers=options["num_workers"], collate_fn=collate_videos)
        written = 0
        for batch in tqdm(loader, desc=f"Extract {split}", unit="batch", disable=rank != 0):
            valid = []
            for frames, entry, error in batch:
                if error is None:
                    valid.append((frames, entry))
                elif options["skip_bad_videos"]:
                    failures.append(dict(video=entry, error=error))
                else:
                    raise RuntimeError(f"{entry}: {error}")
            if not valid:
                continue
            try:
                features = encode([frames for frames, _ in valid])
            except Exception:
                if not options["skip_bad_videos"]:
                    raise
                features = None
            for i, (frames, entry) in enumerate(valid):
                try:
                    tokens = features[i] if features is not None else encode([frames])[0]
                    if not tokens.isfinite().all():
                        raise ValueError("Non-finite V-JEPA 2 output")
                except Exception as exc:
                    if not options["skip_bad_videos"]:
                        raise
                    failures.append(dict(video=entry["video"], error=str(exc)))
                    continue
                atomic_save(root / (entry["video"] + ".vjepa.pt"),
                            dict(tokens=tokens.contiguous().clone(), signature=signature, entry=entry))
                written += 1
        counts = torch.tensor([written, len(local) - len(pending), len(pending) - written])
        dist.all_reduce(counts)
        logger.info("%s written=%d cached=%d failed=%d", split, *counts.tolist())
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(failures, gathered, dst=0)
    if rank == 0:
        atomic_save(root / "skipped_videos.json", [record for shard in gathered for record in shard])
        logger.info("Extraction complete: %s", root)


if __name__ == "__main__":
    with open(os.environ["CONFIG"], encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    with event_logger("detect.extract", cfg["extract"]["log_file"], rank == 0) as logger:
        try:
            if device.type == "cuda":
                torch.cuda.set_device(device)
            dist.init_process_group("gloo")
            extract(cfg, device, rank, dist.get_world_size(), logger)
        except Exception:
            logger.exception("Extraction failed")
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
