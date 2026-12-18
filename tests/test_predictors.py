import copy
import itertools
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from detect.model.classifier import BinaryClassificationHead
from detect.model.predictor import (
    InterpolationPredictor, MaskTemporalPredictor, build_predictor,
)
from detect.test import load_models, run_test
from detect.train import train


class PredictorTests(unittest.TestCase):
    def test_interpolation_and_extrapolation(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Visible anchors (1, 2), (3, 10), (6, 16): slopes 4 then 2.
                tokens = torch.tensor([999., 2., 999., 10., 999., 999., 16., 999.], device=device)
                tokens = tokens[None, :, None]
                mask = torch.tensor([[True, False, True, False, True, True, False, True]], device=device)
                expected = torch.tensor([-2., 2., 6., 10., 12., 14., 16., 18.], device=device)
                output = InterpolationPredictor(1)(tokens, mask)
                torch.testing.assert_close(output[0, :, 0], expected)

    def test_all_mask_patterns_reconstruct_affine_sequences(self):
        frames = 8
        masks = [bits for bits in itertools.product([False, True], repeat=frames)
                 if sum(bits) <= frames - 2]
        mask = torch.tensor(masks)
        time = torch.arange(frames).float()
        expected = torch.stack((3 * time - 7, -2 * time + 5), dim=-1)
        expected = expected.unsqueeze(0).expand(len(masks), -1, -1)
        tokens = expected.masked_fill(mask.unsqueeze(-1), 10000.)
        torch.testing.assert_close(InterpolationPredictor(2)(tokens, mask), expected)

    def test_single_visible_no_mask_empty_batch_and_all_masked(self):
        predictor = InterpolationPredictor(2)
        tokens = torch.randn(3, 6, 2)
        mask = torch.ones(3, 6, dtype=torch.bool)
        mask[0, 0] = mask[1, 3] = mask[2, 5] = False
        expected = torch.stack([tokens[0, 0], tokens[1, 3], tokens[2, 5]])
        torch.testing.assert_close(predictor(tokens, mask), expected[:, None].expand(-1, 6, -1))
        torch.testing.assert_close(predictor(tokens, torch.zeros_like(mask)), tokens)
        self.assertEqual(predictor(tokens[:0], mask[:0]).shape, (0, 6, 2))
        with self.assertRaisesRegex(ValueError, "visible"):
            predictor(tokens, torch.ones_like(mask))
        self.assertEqual(list(predictor.parameters()), [])

    def test_masked_values_cannot_influence_predictions(self):
        tokens = torch.randn(2, 8, 3, requires_grad=True)
        mask = torch.tensor([[True, True, False, False, False, False, False, False],
                             [False, False, True, True, True, False, False, False]])
        predictor = InterpolationPredictor(3)
        output = predictor(tokens, mask)
        changed = tokens.detach().masked_fill(mask.unsqueeze(-1), float("nan"))
        torch.testing.assert_close(predictor(changed, mask)[mask], output[mask])
        output[mask].sum().backward()
        self.assertTrue((tokens.grad[mask] == 0).all())

    def test_factory_and_legacy_checkpoint(self):
        config = dict(dim=4, hidden_dim=8, num_layers=1, nhead=2, max_frames=8, dropout=0.)
        self.assertIsInstance(build_predictor(config), MaskTemporalPredictor)
        self.assertNotIn("type", config)
        self.assertIsInstance(build_predictor(dict(config, type="interpolation")), InterpolationPredictor)
        with self.assertRaisesRegex(ValueError, "Unknown predictor"):
            build_predictor(dict(config, type="invalid"))
        model = dict(predictor=config, pooling="mean_abs_concat",
                     classifier=dict(input_dim=8, hidden_dim=4, dropout=0., output_dim=2))
        predictor = build_predictor(config).eval()
        classifier = BinaryClassificationHead(**model["classifier"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save(dict(config=dict(model=model), predictor=predictor.state_dict(),
                            classifier=classifier.state_dict()), path)
            loaded, _ = load_models(path, torch.device("cpu"))
            tokens = torch.randn(2, 6, 4)
            mask = torch.zeros(2, 6, dtype=torch.bool)
            mask[:, 2:4] = True
            torch.testing.assert_close(loaded(tokens, mask), predictor(tokens, mask))

    def test_classifier_only_training_and_test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            for split in ["train", "val", "test"]:
                for label, category in enumerate(["real", "fake"]):
                    relative = Path(split) / category / category / "sample.mp4"
                    path = data / (relative.as_posix() + ".ijepa.pt")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    entry = dict(id=relative.with_suffix("").as_posix(), video=relative.as_posix(),
                                 source=category, label=label, fps=8., num_frames=8)
                    torch.save(dict(entry=entry, tokens=torch.randn(4, 3)), path)
            cfg = dict(
                dataset=dict(root=str(data)),
                model=dict(predictor=dict(type="interpolation", dim=3), pooling="mean_abs_concat",
                           classifier=dict(input_dim=6, hidden_dim=4, dropout=0., output_dim=2)),
                mask=dict(num_frames=4, strategies=[dict(name="block", weight=1, mask_ratio=0.5)]),
                train=dict(seed=42, classifier_epochs=1, classifier_lr=0.001, weight_decay=0.,
                           batch_size=2, num_workers=0, output_dir=str(root / "checkpoints")),
                test=dict(checkpoint=str(root / "checkpoints/classifier_best.pt"),
                          output_dir=str(root / "scores"), num_frames=4, mask_length=2,
                          batch_size=2, num_workers=0),
            )
            for purpose, split in [("classifier_train", "train"), ("classifier_val", "val"), ("test", "test")]:
                cfg["dataset"][purpose] = dict(split=split, sources=None, cache_suffix=".ijepa.pt")
            # No predictor datasets, epochs, or LR: none should be accessed.
            logger = logging.getLogger("test.interpolation")
            with patch("torch.distributed.get_rank", return_value=0), \
                 patch("torch.distributed.get_world_size", return_value=1), \
                 patch("torch.distributed.all_reduce"), patch("torch.distributed.barrier"):
                train(cfg, torch.device("cpu"), logger)
                checkpoint = Path(cfg["test"]["checkpoint"])
                state = torch.load(checkpoint, weights_only=True)
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(state["predictor"], {})
                self.assertEqual(state["stage"], "classifier")
                self.assertFalse(list(checkpoint.parent.glob("predictor_*.pt")))
                loaded, _ = load_models(checkpoint, torch.device("cpu"))
                self.assertIsInstance(loaded, InterpolationPredictor)
                with patch("torch.distributed.gather_object", side_effect=lambda rows, shards, dst: shards.__setitem__(0, rows)), \
                     patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                    run_test(cfg, torch.device("cpu"), logger)
                lines = (root / "scores/scores.csv").read_text().splitlines()
                self.assertEqual(len(lines), 3)
                self.assertIn("score_0_1,score_1_2,score_2_3", lines[0])

    def test_repository_configs(self):
        for name, dim, frames in [("dinov3", 1024, 8), ("ijepa", 1280, 8), ("vjepa", 1024, 4)]:
            cfg = yaml.safe_load(Path(f"configs/config_{name}.yaml").read_text())
            self.assertIsInstance(build_predictor(cfg["model"]["predictor"]), InterpolationPredictor)
            self.assertEqual(cfg["model"]["predictor"]["dim"], dim)
            self.assertEqual(cfg["model"]["classifier"]["input_dim"], 2 * dim)
            self.assertEqual(cfg["mask"]["num_frames"], frames)
            self.assertEqual(cfg["test"]["num_frames"], frames)
            self.assertEqual(cfg["test"]["checkpoint"], cfg["train"]["output_dir"] + "/classifier_best.pt")
            self.assertEqual(cfg["analyze"]["csv"], cfg["test"]["output_dir"] + "/scores.csv")
            transformer = copy.deepcopy(cfg["model"]["predictor"])
            transformer.update(type="transformer", hidden_dim=8, num_layers=1, nhead=2)
            self.assertIsInstance(build_predictor(transformer), MaskTemporalPredictor)


if __name__ == "__main__":
    unittest.main()
