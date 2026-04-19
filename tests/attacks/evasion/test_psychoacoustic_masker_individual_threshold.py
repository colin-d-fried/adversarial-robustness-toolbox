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
Regression tests for ``PsychoacousticMasker.calculate_individual_threshold``.

The method computes the per-masker individual masking threshold described in
Lin and Abdulla (2015). It was recently vectorised with NumPy broadcasting; these
tests pin down the numerical output so future refactors cannot silently change
behaviour on representative inputs.

Tests are framework-agnostic (pure NumPy).
"""
from __future__ import absolute_import, division, print_function, unicode_literals

import logging

import numpy as np
import pytest

from art.attacks.evasion.imperceptible_asr.imperceptible_asr import PsychoacousticMasker
from tests.utils import ARTTestException

logger = logging.getLogger(__name__)


def _reference_individual_threshold(masker: PsychoacousticMasker, maskers: np.ndarray, masker_idx: np.ndarray) -> np.ndarray:
    """
    Scalar reference implementation of ``calculate_individual_threshold``
    mirroring the per-masker loop that the production code replaces.

    Used only to pin down the broadcasted implementation against a transparent
    specification.
    """
    delta_shift = -6.025 - 0.275 * masker.bark
    threshold = np.zeros(masker_idx.shape + (masker.bark.size,))
    for k, (z_j, q) in enumerate(zip(masker.bark[masker_idx], maskers)):
        delta_z = masker.bark - z_j
        spread_function = 27 * delta_z
        positive = delta_z > 0
        spread_function[positive] = ((-27 + 0.37 * max(q - 40, 0)) * delta_z)[positive]
        threshold[k, :] = q + delta_shift[masker_idx[k]] + spread_function
    return threshold


class TestPsychoacousticMaskerIndividualThreshold:
    """
    Regression coverage for ``PsychoacousticMasker.calculate_individual_threshold``.
    """

    @pytest.mark.framework_agnostic
    def test_matches_scalar_reference_default(self, art_warning):
        """
        Vectorised output matches a scalar reference implementation for a
        representative set of maskers (mix of below- and above-40dB values,
        which exercises the ``max(masker - 40, 0)`` slope clamp).
        """
        try:
            masker = PsychoacousticMasker()
            masker_idx = np.array([2, 5, 7, 9, 37, 128])
            maskers = np.array([96.0, 40.0, 60.0, 9.0, 80.5, 30.25])

            expected = _reference_individual_threshold(masker, maskers, masker_idx)
            actual = masker.calculate_individual_threshold(maskers, masker_idx)

            assert actual.shape == masker_idx.shape + (masker.window_size // 2 + 1,)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_matches_scalar_reference_edge_clamp(self, art_warning):
        """
        All maskers at or below 40dB exercise the ``max(masker - 40, 0) == 0``
        branch of the slope; the spread function collapses to a uniform slope
        of -27 for ``delta_z > 0``.
        """
        try:
            masker = PsychoacousticMasker()
            masker_idx = np.array([3, 17, 42])
            maskers = np.array([10.0, 25.0, 40.0])

            expected = _reference_individual_threshold(masker, maskers, masker_idx)
            actual = masker.calculate_individual_threshold(maskers, masker_idx)

            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_single_masker_shape(self, art_warning):
        """
        A single-masker input still produces the documented 2-D shape
        ``(num_maskers, window_size // 2 + 1)``.
        """
        try:
            masker = PsychoacousticMasker()
            masker_idx = np.array([11])
            maskers = np.array([55.0])

            threshold = masker.calculate_individual_threshold(maskers, masker_idx)

            assert threshold.shape == (1, masker.window_size // 2 + 1)
            np.testing.assert_allclose(
                threshold, _reference_individual_threshold(masker, maskers, masker_idx), rtol=1e-12, atol=1e-12
            )
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_custom_masker_params(self, art_warning):
        """
        Non-default window/hop/sample-rate still produce a shape consistent
        with ``window_size`` and agree with the scalar reference.
        """
        try:
            masker = PsychoacousticMasker(window_size=1024, hop_size=256, sample_rate=8000)
            masker_idx = np.array([4, 30, 100])
            maskers = np.array([70.0, 45.0, 20.0])

            expected = _reference_individual_threshold(masker, maskers, masker_idx)
            actual = masker.calculate_individual_threshold(maskers, masker_idx)

            assert actual.shape == (3, 1024 // 2 + 1)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        except ARTTestException as e:
            art_warning(e)
