"""检查时间泄漏、padding、交叉式、PLE 分支与监督梯度。"""
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .data import UNK, MISSING, encode_features, fit_preprocessor, read_config, split_masks
from .metrics import compute_metrics
from .model import DCNPle, FeatureEncoder, MatrixCross, multitask_loss


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"user_id": [0, 1, 0], "video_id": [0, 1, 0], "tab": [0, 1, 0],
                                   "tag": ["39,68", None, "39,68"], "video_duration": [10000, 30000, 10000]})

    def test_fit_only_training_and_distinct_videos(self):
        prep = fit_preprocessor(self.frame)
        self.assertEqual(prep["duration_fit_video_count"], 2)
        self.assertEqual(prep["duration_median_seconds"], 20)
        unseen = self.frame.iloc[:1].copy()
        unseen.loc[:, "user_id"] = 999
        unseen.loc[:, "tag"] = "999"
        unseen["video_duration"] = np.nan
        encoded = encode_features(unseen, prep)
        self.assertEqual(encoded["categorical"][0, 0], UNK)
        self.assertEqual(encoded["tags"][0, 0], UNK)
        self.assertEqual(encoded["dense"][0, 1], 1)
        self.assertNotIn("999", prep["vocabularies"]["tag"])
        expected = (np.log1p(20) - prep["duration_log_mean"]) / prep["duration_log_std"]
        self.assertAlmostEqual(float(encoded["dense"][0, 0]), expected, places=5)

    def test_raw_zero_and_missing_tags(self):
        prep = fit_preprocessor(self.frame)
        encoded = encode_features(self.frame, prep)
        self.assertGreaterEqual(encoded["categorical"][0, 0], 3)
        self.assertEqual(encoded["tags"][1].tolist(), [MISSING, 0, 0])

    def test_split_boundary_no_overlap(self):
        frame = pd.DataFrame({"date": [20220501, 20220502, 20220505, 20220506, 20220508]})
        masks = split_masks(frame, read_config())
        self.assertEqual([int(m.sum()) for m in masks.values()], [1, 2, 2])
        with self.assertRaises(ValueError):
            split_masks(frame, {**read_config(), "valid_start": 20220501})


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = read_config()
        self.sizes = {"user_id": 10, "video_id": 10, "tab": 10, "tag": 10}
        self.cats = torch.tensor([[3, 4, 3], [4, 3, 4], [5, 5, 3], [3, 5, 4]])
        self.tags = torch.tensor([[3, 4, 0], [4, 0, 0], [2, 0, 0], [5, 3, 0]])
        self.dense = torch.tensor([[0., 0.], [1., 0.], [-1., 1.], [.5, 0.]])

    def test_tag_pooling_invariant_to_order_and_padding(self):
        encoder = FeatureEncoder(self.sizes, 8)
        original = encoder(self.cats, self.tags, self.dense)
        reverse = encoder(self.cats, self.tags.flip(1), self.dense)
        wider = encoder(self.cats, F.pad(self.tags, (0, 2)), self.dense)
        torch.testing.assert_close(original, reverse)
        torch.testing.assert_close(original, wider)
        self.assertEqual(tuple(original.shape), (4, 34))

    def test_matrix_cross_equation(self):
        cross = MatrixCross(2, 1)
        with torch.no_grad():
            cross.layers[0].weight.copy_(torch.tensor([[1., 2.], [3., 4.]]))
            cross.layers[0].bias.copy_(torch.tensor([.5, -1.]))
        x = torch.tensor([[2., 3.]])
        expected = x * (x @ cross.layers[0].weight.T + cross.layers[0].bias) + x
        torch.testing.assert_close(cross(x), expected)

    def test_three_labels_gradients_and_progressive_branches(self):
        model = DCNPle(self.sizes, self.cfg)
        inputs_seen = []
        handle = model.ple[1].register_forward_pre_hook(lambda module, args: inputs_seen.append(args[0]))
        logits = model(self.cats, self.tags, self.dense)
        handle.remove()
        self.assertEqual(tuple(logits.shape), (4, 3))
        self.assertEqual(len(inputs_seen[0]), 4)
        self.assertTrue(all(tuple(x.shape) == (4, 64) for x in inputs_seen[0]))
        self.assertIsNot(inputs_seen[0][0], inputs_seen[0][1])
        self.assertIsNone(model.ple[-1].shared_gate)
        # click=0 但 long=1、like=1 的样本仍应监督所有任务。
        labels = torch.tensor([[0., 1., 1.], [1., 0., 0.], [0., 0., 0.], [1., 1., 0.]])
        loss, task_losses = multitask_loss(logits, labels)
        reference = sum(F.binary_cross_entropy_with_logits(logits[:, i], labels[:, i]) for i in range(3))
        torch.testing.assert_close(loss, reference)
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for tower in model.towers:
            self.assertGreater(float(tower[-1].weight.grad.abs().sum()), 0)

    def test_metrics_single_class_mark_unavailable(self):
        result = compute_metrics(np.zeros((4, 3)), np.full((4, 3), .1))
        self.assertIsNone(result["is_like"]["roc_auc"])
        self.assertIsNone(result["is_like"]["average_precision"])
        self.assertTrue(np.isfinite(result["mean_log_loss"]))


if __name__ == "__main__":
    unittest.main()
