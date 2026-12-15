"""Score every video once for each contiguous temporal mask."""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset.AIGVDBench import AIGVDBenchDataset
from .model.classifier import BinaryClassificationHead, pool_masked_residuals
from .model.predictor import MaskTemporalPredictor
from .utils.logging_utils import event_logger

def checkpoint_path(cfg):
    return Path(cfg["test"]["checkpoint"]).expanduser()


def output_dir(cfg):
    return Path(cfg["test"]["output_dir"]).expanduser()


def load_models(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "predictor" not in state or "classifier" not in state:
        raise ValueError(f"{path} must contain both predictor and classifier weights")
    model = state["config"]["model"]
    if model["pooling"] != "mean_abs_concat" or model["classifier"]["output_dim"] != 2:
        raise ValueError("Expected mean_abs_concat pooling and two classifier logits")
    predictor = MaskTemporalPredictor(**model["predictor"])
    classifier = BinaryClassificationHead(**model["classifier"])
    predictor.load_state_dict(state["predictor"])
    classifier.load_state_dict(state["classifier"])
    return predictor.to(device).eval(), classifier.to(device).eval()


def write_scores(path, shards, score_columns, expected_count):
    rows = sorted(row for shard in shards for row in shard)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} videos, received {len(rows)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(["basename", "split", "source", "label", *score_columns])
            previous = None
            for row in rows:
                key = row[:3]
                if key == previous:
                    raise ValueError(f"Duplicate video identity: {key}")
                writer.writerow(row)
                previous = key
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@torch.no_grad()
def run_test(cfg, device, logger):
    options = cfg["test"]
    rank, world = dist.get_rank(), dist.get_world_size()
    frames, length = options["num_frames"], options["mask_length"]
    if not 0 < length < frames:
        raise ValueError("mask_length must leave both masked and visible frames")
    checkpoint = checkpoint_path(cfg)
    logger.info("Starting test checkpoint=%s GPUs=%s world_size=%d",
                checkpoint, os.environ["CUDA_VISIBLE_DEVICES"], world)
    predictor, classifier = load_models(checkpoint, device)
    dataset = AIGVDBenchDataset(root=cfg["dataset"]["root"], **cfg["dataset"]["test"])
    loader = DataLoader(dataset, sampler=range(rank, len(dataset), world),
                        batch_size=options["batch_size"], num_workers=options["num_workers"],
                        pin_memory=True)
    starts = range(frames - length + 1)
    columns = [f"score_{start}_{start + length - 1}" for start in starts]
    positions = torch.arange(frames, device=device)
    masks = [(positions >= start) & (positions < start + length) for start in starts]
    logger.info("split=%s videos=%d sources=%s columns=%s", dataset.split, len(dataset),
                dict(dataset.source_counts), columns)
    rows = []
    with tqdm(loader, desc="Test (rank 0)", unit="batch", disable=rank != 0, dynamic_ncols=True) as progress:
        for batch in progress:
            tokens = batch["tokens"].to(device, non_blocking=True)
            if tokens.size(1) != frames:
                raise ValueError(f"Expected {frames} frames, found {tokens.size(1)}")
            scores = []
            for window in masks:
                mask = window.expand(tokens.size(0), -1)
                prediction = predictor(tokens, mask)
                features = pool_masked_residuals(prediction, tokens, mask)
                scores.append(classifier(features).softmax(dim=-1)[:, 1])
            values = torch.stack(scores, dim=1).cpu().tolist()
            for video, split, source, label, vector in zip(
                batch["video"], batch["split"], batch["source"], batch["label"].tolist(), values
            ):
                rows.append((Path(video).name, split, source, label, *vector))
    # Gather CPU records once; ranks with empty or shorter shards can finish independently.
    shards = [None] * world if rank == 0 else None
    dist.gather_object(rows, shards, dst=0)
    if rank == 0:
        path = output_dir(cfg) / "scores.csv"
        write_scores(path, shards, columns, len(dataset))
        logger.info("Saved %d videos with %d scores each to %s", len(dataset), len(columns), path)


if __name__ == "__main__":
    with open(os.environ["CONFIG"], encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    local_rank = int(os.environ["LOCAL_RANK"])
    with event_logger("detect.test", config["test"]["log_file"], int(os.environ["RANK"]) == 0) as logger:
        try:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="gloo")
            run_test(config, torch.device("cuda", local_rank), logger)
        except Exception:
            logger.exception("Test failed")
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
