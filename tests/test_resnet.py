"""CPU checks; no downloads or changes to the real dataset/checkpoints."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from video_action_recognition.data.resnet_transforms import ResNetVideoTransform
from video_action_recognition.models.resnet import ResNetGRU, ResNetMeanPool
from video_action_recognition.training.train_resnet import main


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_frozen_meanpool_embeddings_and_temporal_invariance(self):
        model = ResNetMeanPool(num_classes=3, weights=None)
        model.train()
        backbone = model.encoder.backbone
        before = backbone.bn1.running_mean.clone()
        videos = torch.randn(2, 2, 3, 32, 32)
        embeddings = model.extract_embeddings(videos)
        self.assertEqual(embeddings.shape, (2, 2, 2048))
        loss = nn.CrossEntropyLoss()(model(videos), torch.tensor([0, 1]))
        loss.backward()
        self.assertIsNotNone(model.head[1].weight.grad)
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        torch.testing.assert_close(before, backbone.bn1.running_mean)
        self.assertFalse(backbone.bn1.training)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(videos), model(videos.flip(1)))

    def test_gru_projection_and_layer4_gradients(self):
        model = ResNetGRU(num_classes=3, hidden_dim=8, num_layers=2,
                          projection_dim=16, weights=None)
        model.set_backbone_mode("layer4")
        model.train()
        backbone = model.encoder.backbone
        self.assertFalse(backbone.layer3.training)
        self.assertTrue(backbone.layer4.training)
        before = backbone.bn1.running_mean.clone()
        logits = model(torch.randn(2, 2, 3, 32, 32))
        self.assertEqual(logits.shape, (2, 3))
        logits.sum().backward()
        self.assertTrue(any(p.grad is not None for p in backbone.layer4.parameters()))
        self.assertTrue(all(p.grad is None for p in backbone.layer3.parameters()))
        self.assertIsNotNone(model.rnn.weight_ih_l0.grad)
        self.assertIsNotNone(model.projection.weight.grad)
        torch.testing.assert_close(before, backbone.bn1.running_mean)
        model.eval()
        self.assertFalse(backbone.layer4.training)
        model.set_backbone_mode("full")
        model.train()
        self.assertTrue(backbone.layer1.training)
        self.assertTrue(all(p.requires_grad for p in backbone.parameters()))
        model.set_backbone_mode("frozen")
        self.assertFalse(backbone.layer4.training)
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))

    def test_gru_default_input_and_invalid_video(self):
        model = ResNetGRU(num_classes=3, hidden_dim=8, weights=None)
        self.assertEqual(model.rnn.input_size, 2048)
        model.eval()
        with torch.no_grad():
            self.assertEqual(model(torch.randn(1, 1, 3, 32, 32)).shape, (1, 3))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 32, 32))

    def test_transform_is_consistent_across_clip_and_normalizes_once(self):
        frames = torch.rand(1, 3, 40, 60).repeat(3, 1, 1, 1)
        for training in (False, True):
            transform = ResNetVideoTransform(training=training, image_size=32)
            output = transform(frames)
            self.assertEqual(output.shape, (3, 3, 32, 32))
            torch.testing.assert_close(output[0], output[1])
            self.assertTrue(torch.isfinite(output).all())
            if not training:
                torch.testing.assert_close(output, transform.evaluation(frames))

    def test_training_validation_test_and_reload_both_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Different source groups ensure nonempty grouped train/val/test splits.
            for label in range(2):
                for clip in range(12):
                    folder = root / "frames" / f"class{label}" / f"source{clip}_0"
                    folder.mkdir(parents=True)
                    for frame in (1, 2):
                        image = np.full((40, 48, 3), 40 + label * 120 + frame, dtype=np.uint8)
                        Image.fromarray(image).save(folder / f"{frame:06d}.jpg")
            for architecture in ("meanpool", "gru"):
                argv = ["--model", architecture, "--weights", "none",
                        "--data-root", str(root / "frames"),
                        "--output-dir", str(root / "output"),
                        "--run-name", architecture, "--num-workers", "0",
                        "--batch-size", "4", "--num-frames", "2", "--image-size", "32",
                        "--device", "cpu", "--hidden-dim", "8"]
                if architecture == "gru":
                    argv += ["--epochs", "2", "--backbone-mode", "layer4", "--freeze-epochs", "1"]
                else:
                    argv += ["--epochs", "1"]
                paths = main(argv)
                self.assertTrue(all(p.is_file() for p in paths.values()))
                history = json.loads(paths["history"].read_text())
                self.assertTrue(0 <= history["test_acc"] <= 1)
                checkpoint = torch.load(paths["checkpoint"], weights_only=True)
                cls = ResNetGRU if architecture == "gru" else ResNetMeanPool
                restored = cls(**checkpoint["model_kwargs"], weights=None).eval()
                restored.load_state_dict(checkpoint["model_state_dict"])
                with torch.no_grad():
                    self.assertEqual(restored(torch.randn(1, 2, 3, 32, 32)).shape, (1, 2))
                with self.assertRaises(FileExistsError):
                    main(argv)


if __name__ == "__main__":
    unittest.main()
