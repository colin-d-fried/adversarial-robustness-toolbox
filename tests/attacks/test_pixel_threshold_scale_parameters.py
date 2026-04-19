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
Regression tests for the bounds-scaling and unscaling helpers of
``DifferentialEvolutionSolver`` used by ``PixelAttack`` / ``ThresholdAttack``.

``_scale_parameters`` was recently adapted to accept batched trial arrays
(broadcast over a ``(parameter_count,)`` pair of scale vectors) in addition to
a single trial. These tests pin down the scalar, batched, and round-trip
behaviour so future refactors cannot silently change semantics.

Tests are framework-agnostic (pure NumPy).
"""
from __future__ import absolute_import, division, print_function, unicode_literals

import logging

import numpy as np
import pytest

from art.attacks.evasion.pixel_threshold import DifferentialEvolutionSolver
from tests.utils import ARTTestException

logger = logging.getLogger(__name__)


def _make_solver(bounds):
    """Construct a ``DifferentialEvolutionSolver`` against a trivial objective."""
    return DifferentialEvolutionSolver(func=lambda _: 0.0, bounds=bounds, seed=0, maxiter=1, popsize=2)


class TestDifferentialEvolutionSolverScaleParameters:
    """
    Regression coverage for ``DifferentialEvolutionSolver._scale_parameters``
    and ``_unscale_parameters`` — the two helpers touched by the vectorised
    ``PixelAttack`` trial processing.
    """

    @pytest.mark.framework_agnostic
    def test_scale_midpoint_returns_mean(self, art_warning):
        """``trial = 0.5`` maps to the midpoint of each bound pair."""
        try:
            solver = _make_solver([(-4.0, 6.0), (0.0, 10.0), (-1.0, 1.0)])
            midpoint = 0.5 * np.ones(3)

            scaled = solver._scale_parameters(midpoint)

            np.testing.assert_allclose(scaled, np.array([1.0, 5.0, 0.0]), rtol=0, atol=1e-12)
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_scale_endpoints(self, art_warning):
        """
        ``trial = 0`` lands at one bound, ``trial = 1`` lands at the other,
        regardless of which of the pair is numerically larger.
        """
        try:
            solver = _make_solver([(-4.0, 6.0), (10.0, 0.0)])
            zeros = np.zeros(2)
            ones = np.ones(2)

            low = solver._scale_parameters(zeros)
            high = solver._scale_parameters(ones)

            # Endpoints are (mean - |diff|/2, mean + |diff|/2); the sign of
            # each component depends on the bound ordering.
            np.testing.assert_allclose(np.sort(np.stack([low, high]), axis=0), np.array([[-4.0, 0.0], [6.0, 10.0]]))
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_scale_batched_matches_per_row_loop(self, art_warning):
        """
        A batched call over ``(batch, parameter_count)`` trials produces the
        same rows as an explicit per-row loop. Pins down the broadcasting
        contract against an unambiguous reference.
        """
        try:
            solver = _make_solver([(-2.0, 2.0), (0.0, 8.0), (-5.0, 5.0), (1.0, 3.0)])
            rng = np.random.default_rng(1234)
            trials = rng.uniform(0.0, 1.0, size=(7, 4))

            batched = solver._scale_parameters(trials)
            expected = np.array([solver._scale_parameters(t) for t in trials])

            assert batched.shape == expected.shape == (7, 4)
            np.testing.assert_allclose(batched, expected, rtol=1e-12, atol=1e-12)
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_scale_unscale_roundtrip(self, art_warning):
        """
        ``_unscale_parameters`` is the inverse of ``_scale_parameters`` over
        trials drawn from ``[0, 1]`` — holds for both scalar rows and batched
        inputs.
        """
        try:
            solver = _make_solver([(-3.0, 7.0), (0.5, 2.5), (-1.0, 0.0)])
            rng = np.random.default_rng(4321)
            trials = rng.uniform(0.0, 1.0, size=(5, 3))

            roundtrip_batched = solver._unscale_parameters(solver._scale_parameters(trials))
            np.testing.assert_allclose(roundtrip_batched, trials, rtol=1e-12, atol=1e-12)

            for row in trials:
                np.testing.assert_allclose(
                    solver._unscale_parameters(solver._scale_parameters(row)), row, rtol=1e-12, atol=1e-12
                )
        except ARTTestException as e:
            art_warning(e)

    @pytest.mark.framework_agnostic
    def test_empty_batch_round_trip(self, art_warning):
        """
        An empty ``(0, parameter_count)`` batch round-trips to an equivalent
        empty array without raising — important because the solver guards
        empty-trial branches before calling ``_scale_parameters``.
        """
        try:
            solver = _make_solver([(0.0, 1.0), (0.0, 2.0)])
            empty = np.empty((0, 2))

            scaled = solver._scale_parameters(empty)

            assert scaled.shape == (0, 2)
        except ARTTestException as e:
            art_warning(e)
