# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2024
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
Tests for :class:`HuggingFaceClassifierPyTorch.get_activations` after the switch
from an input-capturing forward hook to an output-capturing forward hook.

The output hook lets the HuggingFace estimator return activations at their
natural rank (e.g. 4D tensors from a ``Conv2d`` layer). Downstream consumers
such as :class:`art.defences.detector.poison.ActivationDefence` are expected
to flatten activations internally when they require 2D arrays for clustering.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

logger = logging.getLogger(__name__)


@pytest.mark.skip_framework(
    "tensorflow1",
    "tensorflow2",
    "tensorflow2v1",
    "keras",
    "kerastf",
    "non_dl_frameworks",
    "mxnet",
    "jax",
)
def test_hf_get_activations_returns_native_shape(art_warning):
    """The output forward hook should return the layer's natural output shape."""
    try:
        from tests.utils import get_image_classifier_hf

        classifier = get_image_classifier_hf(from_logits=True, load_init=False, use_maxpool=True)

        batch_size = 3
        x = np.random.default_rng(0).random((batch_size, 1, 28, 28)).astype(np.float32)

        conv_layer = next(name for name in classifier.layer_names if "conv" in name)

        activations = classifier.get_activations(x, layer=conv_layer, batch_size=batch_size)

        assert isinstance(activations, np.ndarray)
        # Conv2d layer should produce a 4D activation tensor; with input_shape (1, 28, 28)
        # and kernel_size=7 the spatial dims are 28 - 7 + 1 = 22.
        assert activations.ndim == 4
        assert activations.shape[0] == batch_size
        assert activations.shape[2:] == (22, 22)
    except Exception as exception:  # pylint: disable=broad-except
        art_warning(exception)


@pytest.mark.skip_framework(
    "tensorflow1",
    "tensorflow2",
    "tensorflow2v1",
    "keras",
    "kerastf",
    "non_dl_frameworks",
    "mxnet",
    "jax",
)
def test_activation_defence_flattens_non_2d_hf_activations(art_warning):
    """``ActivationDefence._get_activations`` should flatten non-2D HF activations."""
    try:
        from art.defences.detector.poison import ActivationDefence
        from tests.utils import get_image_classifier_hf

        classifier = get_image_classifier_hf(from_logits=True, load_init=False, use_maxpool=True)

        batch_size = 4
        rng = np.random.default_rng(1)
        x_train = rng.random((batch_size, 1, 28, 28)).astype(np.float32)
        y_train = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=batch_size)]

        conv_layer = next(name for name in classifier.layer_names if "conv" in name)

        raw_activations = classifier.get_activations(x_train, layer=conv_layer, batch_size=batch_size)
        assert raw_activations.ndim == 4

        # Wrap the classifier so the activation defence queries the (non-2D) conv layer
        # by exposing exactly one layer name. This exercises the flatten path in
        # ActivationDefence._get_activations without relying on layer-index heuristics.
        class _SingleLayerClassifier:
            def __init__(self, inner, layer_name: str):
                self._inner = inner
                self._layer_name = layer_name

            @property
            def layer_names(self):
                return [self._layer_name]

            @property
            def nb_classes(self):
                return self._inner.nb_classes

            def get_activations(self, x, layer, batch_size):  # noqa: D401, ARG002
                return self._inner.get_activations(x, layer=self._layer_name, batch_size=batch_size)

        defence = ActivationDefence(_SingleLayerClassifier(classifier, conv_layer), x_train, y_train)
        flattened = defence._get_activations()

        assert isinstance(flattened, np.ndarray)
        assert flattened.ndim == 2
        assert flattened.shape[0] == batch_size
        assert flattened.shape[1] == int(np.prod(raw_activations.shape[1:]))
    except Exception as exception:  # pylint: disable=broad-except
        art_warning(exception)
