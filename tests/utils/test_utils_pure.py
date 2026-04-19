# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2026
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Framework-agnostic unit tests for pure-Python helpers in ``art.utils``.

These tests cover numerical utilities, label operations, bounding-box helpers
and a few miscellaneous helpers that do not require any deep-learning
framework to be installed.
"""
from __future__ import absolute_import, division, print_function, unicode_literals

import numpy as np
import pytest

from art import utils


# ---------------------------------------------------------------------------
# Lp projections
# ---------------------------------------------------------------------------


class TestProjection:
    def test_project_linf_scalar_eps(self):
        values = np.array([[2.0, -3.0, 0.5], [0.0, 0.2, -1.5]])
        projected = utils.projection(values.copy(), eps=1.0, norm_p=np.inf)
        assert projected.shape == values.shape
        assert np.all(np.abs(projected) <= 1.0 + 1e-9)
        # Values already inside the ball are left unchanged.
        np.testing.assert_allclose(projected[1, 0], 0.0)

    def test_project_linf_string_eps(self):
        values = np.array([[5.0, -5.0]])
        projected = utils.projection(values, eps=2.0, norm_p="inf")
        np.testing.assert_allclose(projected, np.array([[2.0, -2.0]]))

    def test_project_l2_rescales_to_eps(self):
        values = np.array([[3.0, 4.0]])  # L2 norm = 5
        projected = utils.projection(values, eps=1.0, norm_p=2)
        np.testing.assert_allclose(
            np.linalg.norm(projected, axis=1), np.array([1.0]), atol=1e-6
        )

    def test_project_l1_exact_small_dim(self):
        values = np.array([[2.0, -3.0, 0.5]])
        projected = utils.projection(values, eps=1.0, norm_p=1, suboptimal=False)
        assert np.linalg.norm(projected, ord=1, axis=1)[0] <= 1.0 + 1e-6

    def test_project_l1_exact_large_dim(self):
        # Trigger the projection_l1_1 branch (>29 dims).
        rng = np.random.default_rng(0)
        values = rng.normal(size=(2, 40)) * 3.0
        projected = utils.projection(values, eps=1.0, norm_p=1, suboptimal=False)
        assert np.all(np.linalg.norm(projected, ord=1, axis=1) <= 1.0 + 1e-6)

    def test_project_norm_gt_1_not_supported(self):
        values = np.array([[1.0, 2.0]])
        with pytest.raises(NotImplementedError):
            utils.projection(values, eps=1.0, norm_p=3, suboptimal=False)

    def test_project_norm_lt_1_not_supported(self):
        values = np.array([[1.0, 2.0]])
        with pytest.raises(NotImplementedError):
            utils.projection(values, eps=1.0, norm_p=0.5, suboptimal=False)


# ---------------------------------------------------------------------------
# Random sphere / ball sampling
# ---------------------------------------------------------------------------


class TestRandomSphere:
    def test_random_sphere_inf(self):
        res = utils.random_sphere(nb_points=10, nb_dims=4, radius=2.0, norm=np.inf)
        assert res.shape == (10, 4)
        assert np.all(np.abs(res) <= 2.0 + 1e-9)

    def test_random_sphere_l2(self):
        res = utils.random_sphere(nb_points=8, nb_dims=3, radius=1.0, norm=2)
        assert res.shape == (8, 3)
        # Samples uniformly from the ball -> all within radius.
        assert np.all(np.linalg.norm(res, axis=1) <= 1.0 + 1e-6)

    def test_random_sphere_l1(self):
        res = utils.random_sphere(nb_points=8, nb_dims=3, radius=1.0, norm=1)
        assert res.shape == (8, 3)
        assert np.all(np.sum(np.abs(res), axis=1) <= 1.0 + 1e-6)

    def test_random_sphere_unsupported_norm(self):
        with pytest.raises(NotImplementedError):
            utils.random_sphere(nb_points=1, nb_dims=2, radius=1.0, norm=3)

    def test_random_sphere_l1_array_radius_unsupported(self):
        with pytest.raises(NotImplementedError):
            utils.random_sphere(
                nb_points=2, nb_dims=2, radius=np.array([1.0, 1.0]), norm=1
            )

    def test_uniform_sample_ball_and_sphere(self):
        ball = utils.uniform_sample_from_sphere_or_ball(
            nb_points=6, nb_dims=3, radius=1.0, sample_space="ball", norm=2
        )
        sphere = utils.uniform_sample_from_sphere_or_ball(
            nb_points=6, nb_dims=3, radius=1.0, sample_space="sphere", norm=2
        )
        assert ball.shape == (6, 3)
        assert sphere.shape == (6, 3)
        assert np.all(np.linalg.norm(sphere, axis=1) <= 1.0 + 1e-6)


# ---------------------------------------------------------------------------
# Tanh <-> original
# ---------------------------------------------------------------------------


class TestTanhTransforms:
    def test_tanh_round_trip(self):
        x = np.array([[0.1, 0.4], [0.7, 0.9]])
        y = utils.original_to_tanh(x, clip_min=0.0, clip_max=1.0)
        x2 = utils.tanh_to_original(y, clip_min=0.0, clip_max=1.0)
        np.testing.assert_allclose(x, x2, atol=1e-4)

    def test_tanh_clips_to_bounds(self):
        x = np.array([5.0, -5.0])
        y = utils.original_to_tanh(x, clip_min=0.0, clip_max=1.0)
        # Finite because of the tanh smoother.
        assert np.all(np.isfinite(y))


# ---------------------------------------------------------------------------
# Label operations
# ---------------------------------------------------------------------------


class TestLabelOps:
    def test_to_categorical_infers_nb_classes(self):
        out = utils.to_categorical([0, 1, 2, 1])
        assert out.shape == (4, 3)
        np.testing.assert_array_equal(np.argmax(out, axis=1), [0, 1, 2, 1])

    def test_to_categorical_with_nb_classes(self):
        out = utils.to_categorical([0, 1], nb_classes=5)
        assert out.shape == (2, 5)
        assert out.dtype == np.float32

    def test_float_to_categorical(self):
        labels = np.array([0.2, 0.7, 0.2, 0.9])
        out = utils.float_to_categorical(labels)
        assert out.shape == (4, 3)
        # Same unique value -> same one-hot row.
        np.testing.assert_array_equal(out[0], out[2])

    def test_floats_to_one_hot(self):
        labels = np.array([[0.1, 0.5], [0.2, 0.5], [0.1, 0.8]])
        out = utils.floats_to_one_hot(labels.copy())
        assert out.shape == labels.shape
        # Integer indices only.
        assert np.all(out == out.astype(int))

    def test_check_and_transform_label_format_one_hot_from_indices(self):
        labels = np.array([0, 1, 2, 1])
        out = utils.check_and_transform_label_format(labels, nb_classes=3, return_one_hot=True)
        assert out.shape == (4, 3)

    def test_check_and_transform_label_format_preserves_one_hot(self):
        labels = np.eye(3, dtype=np.float32)[[0, 2, 1]]
        out = utils.check_and_transform_label_format(labels, nb_classes=3, return_one_hot=True)
        np.testing.assert_array_equal(out, labels)

    def test_check_and_transform_label_format_to_indices(self):
        labels = np.eye(3, dtype=np.float32)[[0, 2, 1]]
        out = utils.check_and_transform_label_format(labels, nb_classes=3, return_one_hot=False)
        np.testing.assert_array_equal(out.ravel(), [0, 2, 1])

    def test_check_and_transform_label_format_rejects_non_int_nb_classes(self):
        with pytest.raises(TypeError):
            utils.check_and_transform_label_format(
                np.array([0, 1]), nb_classes=2.0, return_one_hot=True
            )

    def test_random_targets_differ_from_labels(self):
        rng = np.random.default_rng(0)
        labels_one_hot = np.eye(4, dtype=np.float32)[rng.integers(0, 4, size=20)]
        targets = utils.random_targets(labels_one_hot, nb_classes=4)
        assert targets.shape == labels_one_hot.shape
        assert not np.any(np.all(targets == labels_one_hot, axis=1))

    def test_get_label_conf(self):
        y = np.array([[0.1, 0.7, 0.2], [0.4, 0.4, 0.2]])
        confs, labels = utils.get_label_conf(y)
        np.testing.assert_allclose(confs, [0.7, 0.4])
        np.testing.assert_array_equal(labels, [1, 0])

    def test_get_labels_np_array_2d(self):
        preds = np.array([[0.1, 0.9], [0.8, 0.2]])
        out = utils.get_labels_np_array(preds)
        np.testing.assert_array_equal(out, np.array([[0, 1], [1, 0]], dtype=np.uint8))

    def test_get_labels_np_array_1d(self):
        # 1D path compares preds against np.round(preds); integer-valued
        # entries survive, fractional ones do not.
        preds = np.array([0.0, 1.0, 0.5])
        out = utils.get_labels_np_array(preds)
        np.testing.assert_array_equal(out, np.array([1, 1, 0], dtype=np.uint8))


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------


class TestFeatureHelpers:
    def test_get_feature_values_single(self):
        x = np.array([1, 3, 2, 3, 1])
        assert utils.get_feature_values(x, single_index_feature=True) == [1, 2, 3]

    def test_get_feature_values_multi(self):
        x = np.array([[1, 10], [2, 10], [1, 20]])
        assert utils.get_feature_values(x, single_index_feature=False) == [[1, 2], [10, 20]]

    def test_get_feature_index_int_passthrough(self):
        assert utils.get_feature_index(5) == 5

    def test_get_feature_index_slice_size_one(self):
        assert utils.get_feature_index(slice(2, 3, 1)) == 2

    def test_get_feature_index_fills_missing_params(self):
        assert utils.get_feature_index(slice(None, 5, None)) == slice(0, 5, 1)

    def test_remove_attacked_feature_removes_int(self):
        feats = [1, 2, 3]
        utils.remove_attacked_feature(2, feats)
        assert feats == [1, 3]

    def test_remove_attacked_feature_nop_on_none(self):
        utils.remove_attacked_feature(1, None)  # should not raise

    def test_remove_attacked_feature_nop_on_slice(self):
        feats = [1, 2]
        utils.remove_attacked_feature(slice(0, 2), feats)
        assert feats == [1, 2]


# ---------------------------------------------------------------------------
# Accuracy / bounding-box helpers
# ---------------------------------------------------------------------------


class TestAccuracyAndBBox:
    def test_compute_accuracy_all_correct(self):
        preds = np.eye(3)
        labels = np.eye(3)
        acc, cov = utils.compute_accuracy(preds, labels)
        assert acc == pytest.approx(1.0)
        assert cov == pytest.approx(1.0)

    def test_compute_accuracy_with_abstain(self):
        preds = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        labels = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
        acc_abstain, cov = utils.compute_accuracy(preds, labels, abstain=True)
        acc_no_abstain, _ = utils.compute_accuracy(preds, labels, abstain=False)
        # Abstained sample excluded from accuracy denominator when abstain=True.
        assert acc_abstain == pytest.approx(0.5)
        assert acc_no_abstain == pytest.approx(1.0 / 3.0)
        assert cov == pytest.approx(2.0 / 3.0)

    def test_iou_identical_boxes(self):
        box = np.array([0, 0, 10, 10])
        assert utils.intersection_over_union(box, box) == pytest.approx(1.0)

    def test_iou_disjoint_boxes(self):
        b1 = np.array([0, 0, 5, 5])
        b2 = np.array([10, 10, 15, 15])
        assert utils.intersection_over_union(b1, b2) == 0.0

    def test_ioa_half_overlap(self):
        b1 = np.array([0, 0, 9, 9])  # area 100
        b2 = np.array([0, 0, 4, 9])  # fully inside b1 on the left, area 50
        ioa = utils.intersection_over_area(b1, b2)
        assert ioa == pytest.approx(0.5)

    def test_non_maximum_suppression(self):
        boxes = np.array(
            [
                [0, 0, 10, 10],
                [1, 1, 11, 11],  # duplicate of box 0 (same label)
                [100, 100, 110, 110],
            ],
            dtype=float,
        )
        preds = {
            "boxes": boxes,
            "labels": np.array([1, 1, 1]),
            "scores": np.array([0.9, 0.8, 0.7]),
        }
        filtered = utils.non_maximum_suppression(preds, iou_threshold=0.5)
        # Duplicate suppressed; two boxes survive.
        assert filtered["boxes"].shape[0] == 2

    def test_non_maximum_suppression_confidence_filter(self):
        preds = {
            "boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float),
            "labels": np.array([0, 0]),
            "scores": np.array([0.9, 0.1]),
        }
        filtered = utils.non_maximum_suppression(preds, iou_threshold=0.5, confidence_threshold=0.5)
        assert filtered["boxes"].shape[0] == 1
        assert filtered["scores"][0] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Clip / segment / probability helpers
# ---------------------------------------------------------------------------


class TestMiscHelpers:
    def test_clip_and_round_disabled_when_round_samples_zero(self):
        x = np.array([0.1, 0.2])
        out = utils.clip_and_round(x.copy(), clip_values=(0.0, 1.0), round_samples=0.0)
        np.testing.assert_array_equal(out, x)

    def test_clip_and_round_applies_clip_and_resolution(self):
        x = np.array([-0.5, 0.33, 1.2])
        out = utils.clip_and_round(x.copy(), clip_values=(0.0, 1.0), round_samples=0.1)
        np.testing.assert_allclose(out, np.array([0.0, 0.3, 1.0]))

    def test_preprocess_scales_and_one_hots(self):
        x = np.array([[0.0, 10.0], [5.0, 10.0]])
        y = np.array([0, 1])
        x_p, y_p = utils.preprocess(x, y, nb_classes=3)
        assert x_p.min() == 0.0 and x_p.max() == 1.0
        assert y_p.shape == (2, 3)

    def test_segment_by_class_index_labels(self):
        data = np.array([10, 20, 30, 40])
        classes = np.array([0, 1, 0, 1])
        groups = utils.segment_by_class(data, classes, num_classes=2)
        np.testing.assert_array_equal(groups[0], [10, 30])
        np.testing.assert_array_equal(groups[1], [20, 40])

    def test_segment_by_class_one_hot_labels(self):
        data = np.array([10, 20, 30])
        classes = np.eye(3, dtype=int)[[2, 0, 1]]
        groups = utils.segment_by_class(data, classes, num_classes=3)
        np.testing.assert_array_equal(groups[0], [20])
        np.testing.assert_array_equal(groups[1], [30])
        np.testing.assert_array_equal(groups[2], [10])

    def test_is_probability_true(self):
        assert utils.is_probability(np.array([0.2, 0.3, 0.5]))

    def test_is_probability_false_out_of_range(self):
        assert not utils.is_probability(np.array([-0.1, 0.6, 0.5]))

    def test_is_probability_false_sum_not_one(self):
        assert not utils.is_probability(np.array([0.1, 0.1, 0.1]))

    def test_is_probability_array_1d(self):
        assert utils.is_probability_array(np.array([0.5, 0.5]))

    def test_is_probability_array_2d(self):
        arr = np.array([[0.2, 0.8], [0.9, 0.1]])
        assert utils.is_probability_array(arr)

    def test_is_probability_array_2d_invalid(self):
        arr = np.array([[0.2, 0.8], [0.9, 0.5]])
        assert not utils.is_probability_array(arr)

    def test_pad_sequence_input(self):
        x = np.empty(3, dtype=object)
        x[0] = np.array([1, 2, 3], dtype=np.int64)
        x[1] = np.array([4, 5], dtype=np.int64)
        x[2] = np.array([6], dtype=np.int64)
        padded, mask = utils.pad_sequence_input(x)
        assert padded.shape == (3, 3)
        assert mask.shape == (3, 3)
        np.testing.assert_array_equal(padded[0], [1, 2, 3])
        np.testing.assert_array_equal(padded[1], [4, 5, 0])
        np.testing.assert_array_equal(padded[2], [6, 0, 0])
        np.testing.assert_array_equal(mask[2], [True, False, False])

    def test_make_directory(self, tmp_path):
        target = tmp_path / "nested" / "dir"
        utils.make_directory(str(target))
        assert target.is_dir()
        # Calling again should be a no-op.
        utils.make_directory(str(target))
