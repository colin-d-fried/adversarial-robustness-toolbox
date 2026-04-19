"""
Module implementing postprocessing defences against adversarial attacks.

Postprocessors transform a classifier's **output** (logits, probabilities,
or class labels) before it is returned to the caller. They are primarily
aimed at defending against **model-extraction** and
**query-based evasion** attacks that rely on high-fidelity output.

Operates on classifier output — modality-agnostic
-------------------------------------------------
- ``ClassLabels``: returns argmax labels only, discarding scores.
  Defeats score-based extraction.
- ``GaussianNoise``: adds Gaussian noise to predicted scores.
- ``HighConfidence``: zeroes out predictions below a confidence
  threshold.
- ``ReverseSigmoid``: applies a reverse-sigmoid transform to perturb
  scores while preserving ranking (Lee et al. 2019).
- ``Rounded``: rounds scores to a fixed decimal precision.

All postprocessors are modality-agnostic — they operate on the
classifier's (batch, n_classes) output array regardless of whether the
inputs were images, audio, or tabular data.
"""

from art.defences.postprocessor.class_labels import ClassLabels
from art.defences.postprocessor.gaussian_noise import GaussianNoise
from art.defences.postprocessor.high_confidence import HighConfidence
from art.defences.postprocessor.postprocessor import Postprocessor
from art.defences.postprocessor.reverse_sigmoid import ReverseSigmoid
from art.defences.postprocessor.rounded import Rounded
