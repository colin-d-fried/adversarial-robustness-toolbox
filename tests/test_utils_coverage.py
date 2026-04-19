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
"""
Framework-agnostic unit tests targeting uncovered branches in ``art.utils``.

These tests intentionally avoid TensorFlow/PyTorch/Keras so they can run in any
framework slice of the CI matrix.
"""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pytest

from art.utils import (
    check_and_transform_label_format,
    clip_and_round,
    float_to_categorical,
    floats_to_one_hot,
    get_feature_index,
    get_feature_values,
    get_labels_np_array,
    intersection_over_area,
    intersection_over_union,
    is_probability,
    is_probability_array,
    make_directory,
    non_maximum_suppression,
    pad_sequence_input,
    projection_l1_1,
    projection_l1_2,
    remove_attacked_feature,
    segment_by_class,
    to_categorical,
    uniform_sample_from_sphere_or_ball,
)


@pytest.mark.framework_agnostic
class TestLabelHelpers(unittest.TestCase):
    """Label / one-hot helpers."""

    def test_to_categorical_default_nb_classes(self) -> None:
        labels = np.array([0, 1, 2, 1])
        one_hot = to_categorical(labels)
        self.assertEqual(one_hot.shape, (4, 3))
        np.testing.assert_array_equal(np.argmax(one_hot, axis=1), labels)
        self.assertTrue(np.all(one_hot.sum(axis=1) == 1))

    def test_to_categorical_list_input(self) -> None:
        one_hot = to_categorical([0, 2], nb_classes=3)
        np.testing.assert_array_equal(one_hot, np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32))

    def test_float_to_categorical_auto_classes(self) -> None:
        labels = np.array([0.1, 0.5, 0.9, 0.1])
        categorical = float_to_categorical(labels)
        self.assertEqual(categorical.shape, (4, 3))
        np.testing.assert_array_equal(categorical[0], categorical[3])
        self.assertTrue(np.all(categorical.sum(axis=1) == 1))

    def test_float_to_categorical_explicit_classes(self) -> None:
        labels = np.array([0.1, 0.5])
        categorical = float_to_categorical(labels, nb_classes=5)
        self.assertEqual(categorical.shape, (2, 5))

    def test_floats_to_one_hot_normalises_columns(self) -> None:
        labels = np.array([[0.2, 10.0], [0.8, 20.0], [0.2, 30.0]])
        encoded = floats_to_one_hot(labels)
        self.assertEqual(encoded.dtype, np.float32)
        np.testing.assert_array_equal(encoded[:, 0], np.array([0, 1, 0], dtype=np.float32))
        np.testing.assert_array_equal(encoded[:, 1], np.array([0, 1, 2], dtype=np.float32))

    def test_check_and_transform_label_format_from_indices(self) -> None:
        y = np.array([0, 1, 2])
        one_hot = check_and_transform_label_format(y, nb_classes=3, return_one_hot=True)
        np.testing.assert_array_equal(one_hot, np.eye(3))

    def test_check_and_transform_label_format_to_indices(self) -> None:
        y = np.eye(3)
        indices = check_and_transform_label_format(y, nb_classes=3, return_one_hot=False)
        np.testing.assert_array_equal(np.squeeze(indices), np.array([0, 1, 2]))

    def test_check_and_transform_label_format_binary_to_one_hot(self) -> None:
        y = np.array([[0], [1], [1], [0]])
        one_hot = check_and_transform_label_format(y, nb_classes=2, return_one_hot=True)
        self.assertEqual(one_hot.shape, (4, 2))
        np.testing.assert_array_equal(one_hot.sum(axis=1), np.ones(4))

    def test_get_labels_np_array(self) -> None:
        preds = np.array([[0.1, 0.7, 0.2], [0.6, 0.1, 0.3]])
        labels = get_labels_np_array(preds)
        self.assertEqual(labels.shape, (2, 3))
        np.testing.assert_array_equal(np.argmax(labels, axis=1), np.argmax(preds, axis=1))


@pytest.mark.framework_agnostic
class TestFeatureHelpers(unittest.TestCase):
    """Feature-index / feature-value helpers used by attribute inference attacks."""

    def test_get_feature_values_single_column(self) -> None:
        x = np.array([3, 1, 2, 1, 3])
        self.assertEqual(get_feature_values(x, single_index_feature=True), [1, 2, 3])

    def test_get_feature_values_multi_column(self) -> None:
        x = np.array([[0, 1], [1, 0], [0, 1], [1, 2]])
        self.assertEqual(
            get_feature_values(x, single_index_feature=False),
            [[0, 1], [0, 1, 2]],
        )

    def test_get_feature_index_integer_passthrough(self) -> None:
        self.assertEqual(get_feature_index(7), 7)

    def test_get_feature_index_single_slice_collapses(self) -> None:
        self.assertEqual(get_feature_index(slice(3, 4)), 3)

    def test_get_feature_index_multi_slice_preserved(self) -> None:
        result = get_feature_index(slice(2, 6))
        self.assertIsInstance(result, slice)
        self.assertEqual((result.start, result.stop, result.step), (2, 6, 1))

    def test_get_feature_index_none_start_filled(self) -> None:
        result = get_feature_index(slice(None, 4, 1))
        self.assertIsInstance(result, slice)
        self.assertEqual(result.start, 0)

    def test_remove_attacked_feature_integer_in_list_removed(self) -> None:
        non_numerical = [2, 4, 6]
        remove_attacked_feature(4, non_numerical)
        self.assertEqual(non_numerical, [2, 6])

    def test_remove_attacked_feature_integer_not_in_list_noop(self) -> None:
        non_numerical = [2, 4, 6]
        remove_attacked_feature(3, non_numerical)
        self.assertEqual(non_numerical, [2, 4, 6])

    def test_remove_attacked_feature_integer_no_non_numerical(self) -> None:
        # Must tolerate None for non_numerical_features.
        remove_attacked_feature(3, None)

    def test_remove_attacked_feature_slice_noop(self) -> None:
        non_numerical = [1, 3, 5]
        original = list(non_numerical)
        remove_attacked_feature(slice(0, 2), non_numerical)
        self.assertEqual(non_numerical, original)


@pytest.mark.framework_agnostic
class TestProjectionAndSampling(unittest.TestCase):
    """L1 projection and sphere sampling helpers."""

    def test_projection_l1_1_basic(self) -> None:
        values = np.array([[3.0, -4.0, 0.0]])
        projected = projection_l1_1(values, eps=1.0)
        self.assertLessEqual(np.abs(projected).sum(), 1.0 + 1e-6)

    def test_projection_l1_1_zero_radius_collapses(self) -> None:
        values = np.array([[1.0, -2.0, 3.0]])
        projected = projection_l1_1(values, eps=0.0)
        np.testing.assert_allclose(projected, np.zeros_like(values), atol=1e-9)

    def test_projection_l1_2_batch(self) -> None:
        values = np.array([[3.0, -4.0], [0.5, 0.5]])
        projected = projection_l1_2(values, eps=1.0)
        norms = np.abs(projected).sum(axis=1)
        self.assertTrue(np.all(norms <= 1.0 + 1e-6))

    def test_projection_l1_2_scalar_eps_vs_array(self) -> None:
        values = np.array([[3.0, -4.0], [0.5, 0.5]])
        scalar = projection_l1_2(values.copy(), eps=1.0)
        vector = projection_l1_2(values.copy(), eps=np.array([1.0, 1.0]))
        np.testing.assert_allclose(scalar, vector, atol=1e-6)

    def test_uniform_sample_from_sphere_l2(self) -> None:
        np.random.seed(0)
        samples = uniform_sample_from_sphere_or_ball(
            nb_points=25, nb_dims=4, radius=2.0, sample_space="sphere", norm=2
        )
        norms = np.linalg.norm(samples, axis=1)
        np.testing.assert_allclose(norms, np.full(25, 2.0), rtol=1e-4)

    def test_uniform_sample_from_ball_l2(self) -> None:
        np.random.seed(42)
        samples = uniform_sample_from_sphere_or_ball(
            nb_points=100, nb_dims=3, radius=1.5, sample_space="ball", norm=2
        )
        norms = np.linalg.norm(samples, axis=1)
        self.assertTrue(np.all(norms <= 1.5 + 1e-6))

    def test_uniform_sample_from_ball_linf(self) -> None:
        np.random.seed(0)
        samples = uniform_sample_from_sphere_or_ball(
            nb_points=40, nb_dims=5, radius=1.0, sample_space="ball", norm=np.inf
        )
        self.assertTrue(np.all(np.abs(samples) <= 1.0 + 1e-6))

    def test_uniform_sample_from_sphere_l1(self) -> None:
        np.random.seed(1)
        samples = uniform_sample_from_sphere_or_ball(
            nb_points=30, nb_dims=3, radius=1.0, sample_space="sphere", norm=1
        )
        l1_norms = np.sum(np.abs(samples), axis=1)
        np.testing.assert_allclose(l1_norms, np.ones(30), rtol=1e-6)

    def test_uniform_sample_unsupported_norm_raises(self) -> None:
        with self.assertRaises(NotImplementedError):
            uniform_sample_from_sphere_or_ball(
                nb_points=1, nb_dims=2, radius=1.0, sample_space="ball", norm=3
            )


@pytest.mark.framework_agnostic
class TestProbabilityHelpers(unittest.TestCase):
    def test_is_probability_true(self) -> None:
        self.assertTrue(is_probability(np.array([0.2, 0.3, 0.5])))

    def test_is_probability_false_sum(self) -> None:
        self.assertFalse(is_probability(np.array([0.2, 0.3, 0.6])))

    def test_is_probability_false_negative(self) -> None:
        self.assertFalse(is_probability(np.array([-0.1, 0.6, 0.5])))

    def test_is_probability_array_1d(self) -> None:
        self.assertTrue(is_probability_array(np.array([0.5, 0.5])))

    def test_is_probability_array_2d(self) -> None:
        self.assertTrue(
            is_probability_array(np.array([[0.2, 0.8], [0.5, 0.5]]))
        )

    def test_is_probability_array_2d_rejects_out_of_range(self) -> None:
        self.assertFalse(
            is_probability_array(np.array([[1.2, -0.2], [0.5, 0.5]]))
        )


@pytest.mark.framework_agnostic
class TestBoundingBoxHelpers(unittest.TestCase):
    def test_iou_disjoint(self) -> None:
        self.assertAlmostEqual(
            intersection_over_union(np.array([0, 0, 2, 2]), np.array([10, 10, 12, 12])),
            0.0,
        )

    def test_iou_identical(self) -> None:
        self.assertAlmostEqual(
            intersection_over_union(np.array([0, 0, 3, 3]), np.array([0, 0, 3, 3])),
            1.0,
        )

    def test_iou_partial_overlap(self) -> None:
        iou = intersection_over_union(np.array([0, 0, 4, 4]), np.array([2, 2, 6, 6]))
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

    def test_ioa_full_containment(self) -> None:
        ioa = intersection_over_area(np.array([1, 1, 3, 3]), np.array([0, 0, 10, 10]))
        self.assertAlmostEqual(ioa, 1.0)

    def test_ioa_disjoint(self) -> None:
        self.assertAlmostEqual(
            intersection_over_area(np.array([0, 0, 2, 2]), np.array([10, 10, 12, 12])),
            0.0,
        )

    def test_non_maximum_suppression_removes_overlap(self) -> None:
        preds = {
            "boxes": np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]),
            "labels": np.array([1, 1, 1]),
            "scores": np.array([0.9, 0.8, 0.95]),
        }
        filtered = non_maximum_suppression(preds, iou_threshold=0.3)
        # The highest-scoring overlapping pair (idx 0 vs idx 1) should leave only one.
        self.assertEqual(filtered["boxes"].shape[0], 2)
        # The disjoint box (50,50,60,60) must survive.
        surviving = filtered["boxes"].tolist()
        self.assertIn([50, 50, 60, 60], surviving)

    def test_non_maximum_suppression_with_confidence_filter(self) -> None:
        preds = {
            "boxes": np.array([[0, 0, 10, 10], [50, 50, 60, 60]]),
            "labels": np.array([1, 2]),
            "scores": np.array([0.9, 0.1]),
        }
        filtered = non_maximum_suppression(preds, iou_threshold=0.5, confidence_threshold=0.2)
        self.assertEqual(filtered["boxes"].shape[0], 1)
        np.testing.assert_array_equal(filtered["scores"], np.array([0.9]))

    def test_non_maximum_suppression_different_labels_kept(self) -> None:
        preds = {
            "boxes": np.array([[0, 0, 10, 10], [1, 1, 11, 11]]),
            "labels": np.array([1, 2]),
            "scores": np.array([0.9, 0.8]),
        }
        filtered = non_maximum_suppression(preds, iou_threshold=0.1)
        self.assertEqual(filtered["boxes"].shape[0], 2)


@pytest.mark.framework_agnostic
class TestMiscUtilities(unittest.TestCase):
    def test_make_directory_creates_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "nested", "subdir")
            make_directory(target)
            self.assertTrue(os.path.isdir(target))
            # Second call on an existing directory must not raise.
            make_directory(target)
            self.assertTrue(os.path.isdir(target))

    def test_clip_and_round_respects_bounds(self) -> None:
        x = np.array([-0.3, 0.26, 0.74, 1.5])
        out = clip_and_round(x, clip_values=(0.0, 1.0), round_samples=0.25)
        self.assertTrue(np.all(out >= 0.0))
        self.assertTrue(np.all(out <= 1.0))
        np.testing.assert_allclose(out, np.array([0.0, 0.25, 0.75, 1.0]))

    def test_clip_and_round_none_is_noop(self) -> None:
        x = np.array([0.123, 0.456])
        np.testing.assert_array_equal(clip_and_round(x, clip_values=None, round_samples=0), x)

    def test_segment_by_class(self) -> None:
        data = np.array([[1, 0], [2, 0], [3, 0], [4, 0]])
        classes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
        segmented = segment_by_class(data, classes, num_classes=3)
        self.assertEqual(len(segmented), 3)
        self.assertEqual(segmented[0].shape[0], 2)
        self.assertEqual(segmented[1].shape[0], 1)
        self.assertEqual(segmented[2].shape[0], 1)

    def test_pad_sequence_input(self) -> None:
        x = np.array([np.array([1, 2, 3]), np.array([4, 5, 6, 7])], dtype=object)
        padded, mask = pad_sequence_input(x)
        self.assertEqual(padded.shape, (2, 4))
        self.assertEqual(mask.shape, (2, 4))
        np.testing.assert_array_equal(padded[0], np.array([1, 2, 3, 0]))
        np.testing.assert_array_equal(mask[0], np.array([1, 1, 1, 0], dtype=bool))
        np.testing.assert_array_equal(padded[1], np.array([4, 5, 6, 7]))


if __name__ == "__main__":
    unittest.main()
