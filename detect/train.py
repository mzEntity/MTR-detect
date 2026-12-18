"""Two-stage training on cached DINO features. Launch with scripts/train.sh."""

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from .dataset.AIGVDBench import AIGVDBenchDataset
from .model.classifier import BinaryClassificationHead, pool_masked_residuals
from .model.mask import TemporalMaskSampler
from .model.predictor import build_predictor
from .utils.logging_utils import event_logger


class BalancedSampler(DistributedSampler):
    """Draw globally balanced real/fake samples, then shard the draw by rank."""

    def __init__(self, dataset, rank, world, seed):
        super().__init__(dataset, num_replicas=world, rank=rank, seed=seed)
        fake_sources = {
            path.relative_to(dataset.root).parts[2] for path in dataset.paths
            if path.relative_to(dataset.root).parts[1] == "fake"
        }
        weights = []
        for path in dataset.paths:
            _, category, source = path.relative_to(dataset.root).parts[:3]
            count = (dataset.label_counts[0] if category == "real"
                     else len(fake_sources) * dataset.source_counts[source])
            weights.append(1 / count)
        self.weights = torch.tensor(weights, dtype=torch.float64)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=generator)
        return iter(indices[self.rank::self.num_replicas].tolist())


def make_loader(cfg, stage, split, rank, world):
    options = cfg["train"]
    data = cfg["dataset"]
    dataset = AIGVDBenchDataset(root=data["root"], **data[f"{stage}_{split}"])
    if stage == "predictor" and dataset.label_counts[1]:
        raise ValueError(f"Predictor {split} requires real videos only")
    if stage == "classifier" and not all(dataset.label_counts[label] for label in (0, 1)):
        raise ValueError(f"Classifier {split} requires both labels")
    if split == "train":
        sampler = BalancedSampler(dataset, rank, world, options["seed"])
    else:
        sampler = range(rank, len(dataset), world)
    return DataLoader(
        dataset, sampler=sampler, batch_size=options["batch_size"],
        num_workers=options["num_workers"], pin_memory=True,
    )


def run_epoch(loader, stage, active, predictor, optimizer, sampler, generator, device, epoch_label):
    training = optimizer is not None
    active.train(training)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    phase = "train" if training else "val"
    with torch.set_grad_enabled(training), tqdm(
        loader, desc=f"{epoch_label} {stage} {phase}", unit="batch",
        dynamic_ncols=True, disable=dist.get_rank() != 0,
    ) as progress:
        for batch in progress:
            tokens = batch["tokens"].to(device, non_blocking=True)
            mask = sampler(tokens, generator)
            if stage == "predictor":
                prediction = active(tokens, mask)
                target = tokens[mask]
                loss = F.mse_loss(prediction[mask], target)
                count = target.numel()
            else:
                with torch.no_grad():
                    features = pool_masked_residuals(predictor(tokens, mask), tokens, mask)
                labels = batch["label"].to(device, non_blocking=True)
                loss = F.cross_entropy(active(features), labels)
                count = labels.numel()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach().double() * count
            totals[1] += count
            if not progress.disable:
                progress.set_postfix_str(f"batch_loss={loss.detach().item():.5f}", refresh=False)
    dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


def train(cfg, device, logger):
    rank, world = dist.get_rank(), dist.get_world_size()
    options, model = cfg["train"], cfg["model"]
    if model["pooling"] != "mean_abs_concat":
        raise ValueError("Training requires mean_abs_concat pooling")
    if model["classifier"]["input_dim"] != 2 * model["predictor"]["dim"] or model["classifier"]["output_dim"] != 2:
        raise ValueError("Classifier dimensions must match pooled residuals and the two labels")
    predictor_type = model["predictor"].get("type", "transformer")
    if options["classifier_epochs"] < 1:
        raise ValueError("Classifier requires at least one epoch")
    if predictor_type == "transformer" and options["predictor_epochs"] < 1:
        raise ValueError("Transformer predictor requires at least one epoch")
    seed = options["seed"]
    torch.manual_seed(seed + rank)
    predictor = build_predictor(model["predictor"]).to(device)
    classifier = BinaryClassificationHead(**model["classifier"]).to(device)
    mask_sampler = TemporalMaskSampler(**cfg["mask"])
    train_rng = torch.Generator(device=device).manual_seed(seed + rank)
    output = Path(options["output_dir"]).expanduser()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)

    epoch = 0
    stages = [("classifier", classifier)]
    if predictor_type == "transformer":
        stages.insert(0, ("predictor", predictor))
    else:
        logger.info("predictor_type=interpolation: skipping predictor training and validation")
    total_epochs = sum(options[f"{stage}_epochs"] for stage, _ in stages)
    for stage, module in stages:
        if stage == "classifier":
            predictor.requires_grad_(False).eval()
        active = DDP(module, device_ids=[device.index]) if world > 1 else module
        optimizer = torch.optim.AdamW(module.parameters(), lr=options[f"{stage}_lr"],
                                      weight_decay=options["weight_decay"])
        training = make_loader(cfg, stage, "train", rank, world)
        validation = make_loader(cfg, stage, "val", rank, world)
        logger.info("stage=%s epochs=%d lr=%g train_samples=%d val_samples=%d",
                    stage, options[f"{stage}_epochs"], options[f"{stage}_lr"],
                    len(training.dataset), len(validation.dataset))
        best = float("inf")
        for _ in range(options[f"{stage}_epochs"]):
            epoch += 1
            training.sampler.set_epoch(epoch - 1)
            epoch_label = f"Epoch {epoch}/{total_epochs}"
            loss = run_epoch(training, stage, active, predictor, optimizer, mask_sampler, train_rng, device, epoch_label)
            # Repeat validation masks every epoch. Unwrapped modules allow uneven rank lengths.
            val_rng = torch.Generator(device=device).manual_seed(seed + world + rank)
            val_loss = run_epoch(validation, stage, module, predictor, None, mask_sampler, val_rng, device, epoch_label)
            if rank == 0:
                logger.info("epoch=%d/%d stage=%s train_loss=%.6f val_loss=%.6f",
                            epoch, total_epochs, stage, loss, val_loss)
                state = dict(epoch=epoch, stage=stage, config=cfg, val_loss=val_loss,
                             predictor=predictor.state_dict())
                if stage == "classifier":
                    state["classifier"] = classifier.state_dict()
                names = [f"{stage}_last.pt"]
                if val_loss < best:
                    best = val_loss
                    names.append(f"{stage}_best.pt")
                for name in names:
                    temporary = output / f".{name}.{os.getpid()}.tmp"
                    torch.save(state, temporary)
                    temporary.replace(output / name)
                    logger.info("Saved checkpoint %s", output / name)
            dist.barrier()
        del active, optimizer


if __name__ == "__main__":
    with open(os.environ["CONFIG"], encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    local_rank = int(os.environ["LOCAL_RANK"])
    with event_logger("detect.train", config["train"]["log_file"], int(os.environ["RANK"]) == 0) as logger:
        try:
            logger.info("Training started config=%s GPUs=%s world_size=%s seed=%d output_dir=%s",
                        os.environ["CONFIG"], os.environ.get("CUDA_VISIBLE_DEVICES"),
                        os.environ["WORLD_SIZE"], config["train"]["seed"], config["train"]["output_dir"])
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            train(config, torch.device("cuda", local_rank), logger)
            logger.info("Training finished")
        except Exception:
            logger.exception("Training failed")
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
