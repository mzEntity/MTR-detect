"""Compute video-level ROC AUC for each generator against the shared real videos."""

import csv
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from .utils.logging_utils import event_logger

def scores_path(cfg):
    return Path(cfg["analyze"]["csv"]).expanduser()


def output_dir(cfg):
    return Path(cfg["analyze"]["output_dir"]).expanduser()


def read_scores(path):
    real = []
    fake = defaultdict(list)
    identities = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        columns = [field for field in fields if re.fullmatch(r"score_\d+_\d+", field)]
        if not {"basename", "split", "source", "label"}.issubset(fields) or not columns:
            raise ValueError(f"{path}: expected video identity, label and mask score columns")
        if len(set(fields)) != len(fields):
            raise ValueError(f"{path}: duplicate CSV column names")
        for row in tqdm(reader, desc="Read scores", unit="video", dynamic_ncols=True):
            key = (row["basename"], row["split"], row["source"])
            if not all(key) or key in identities:
                raise ValueError(f"{path}:{reader.line_num}: invalid or duplicate video identity {key}")
            identities.add(key)
            if row["label"] not in {"0", "1"}:
                raise ValueError(f"{path}:{reader.line_num}: expected label 0 or 1")
            try:
                scores = [float(row[column]) for column in columns]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: missing or invalid mask score") from exc
            if not all(0 <= score <= 1 for score in scores):
                raise ValueError(f"{path}:{reader.line_num}: mask probabilities must be in [0,1]")
            group = real if row["label"] == "0" else fake[row["source"]]
            group.append(fmean(scores))
    if not real or not fake:
        raise ValueError(f"{path}: ROC AUC requires both real and fake videos")
    return real, fake


def analyze(cfg, logger):
    path = scores_path(cfg)
    logger.info("Reading mask scores from %s", path)
    real, fake = read_scores(path)
    rows = []
    for source in tqdm(sorted(fake), desc="Compute ROC AUC", unit="source", dynamic_ncols=True):
        labels = [0] * len(real) + [1] * len(fake[source])
        auc = roc_auc_score(labels, real + fake[source])
        rows.append((source, auc))
    mean_auc = fmean(auc for _, auc in rows)
    directory = output_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "per_source.csv"
    temporary = directory / f".per_source.{os.getpid()}.tmp"
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source", "auc"])
            writer.writerows(rows)
            writer.writerow(["macro_average", mean_auc])
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info("Macro AUC=%.6f across %d sources (%d shared real videos). Saved %s",
                mean_auc, len(rows), len(real), destination)


if __name__ == "__main__":
    with open(os.environ["CONFIG"], encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    with event_logger("detect.analyze", cfg["analyze"]["log_file"], True) as logger:
        try:
            analyze(cfg, logger)
        except Exception:
            logger.exception("Analysis failed")
            raise
