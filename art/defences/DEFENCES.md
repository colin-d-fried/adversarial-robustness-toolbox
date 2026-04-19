# ART Defences — Overview

This document provides a quick reference for all defences shipped under
`art.defences`. For algorithmic details, see each module's docstring and
the referenced paper; this file focuses on **applicability**: which
framework each defence supports, which data modalities it is designed
for, and any known limitations.

The six top-level defence families are:

| Family | Intervention point | Targets |
| --- | --- | --- |
| `preprocessor` | Inputs, before the model | Evasion, some poisoning |
| `postprocessor` | Model outputs | Extraction, query-based evasion |
| `trainer` | Training loop | Evasion (robust training) |
| `detector.evasion` | Inference time | Evasion (detection) |
| `detector.poison` | Training data | Poisoning / backdoor (detection) |
| `transformer` | Full model transform | Evasion (model-level) |

## Preprocessor defences

Preprocessors transform model inputs before they reach the classifier.
`apply_fit` / `apply_predict` control when each defence is active.

| Defence | Framework | Modality | Notes |
| --- | --- | --- | --- |
| `FeatureSqueezing` | Any | Image | Bit-depth reduction / spatial smoothing |
| `GaussianAugmentation` | Any | Any | Additive Gaussian noise |
| `JpegCompression` | Any | Image | Lossy JPEG round-trip |
| `LabelSmoothing` | Any | Targets only | Label-only; any input modality |
| `PixelDefend` | Any | Image | Purifies via a PixelCNN prior |
| `SpatialSmoothing` | Any | Image | Median-filter smoothing |
| `SpatialSmoothingPyTorch` | PyTorch | Image | Differentiable PyTorch version |
| `SpatialSmoothingTensorFlowV2` | TF2 | Image | Differentiable TF2 version |
| `ThermometerEncoding` | Any | Image | Non-differentiable encoding |
| `TotalVarMin` | Any | Image | Total-variation denoising |
| `CutMix` / `*PyTorch` / `*TensorFlowV2` | Any / PT / TF2 | Image | Train-time augmentation |
| `Cutout` / `*PyTorch` / `*TensorFlowV2` | Any / PT / TF2 | Image | Train-time augmentation |
| `Mixup` / `*PyTorch` / `*TensorFlowV2` | Any / PT / TF2 | Image | Train-time augmentation |
| `Mp3Compression` | Any | Audio | Lossy MP3 round-trip |
| `Mp3CompressionPyTorch` | PyTorch | Audio | Differentiable PyTorch version |
| `Resample` | Any | Audio / time-series | Resampling defence |
| `VideoCompression` | Any | Video | Lossy video round-trip |
| `VideoCompressionPyTorch` | PyTorch | Video | Differentiable PyTorch version |

## Postprocessor defences

Postprocessors operate on the classifier's `(batch, n_classes)` output
and are modality-agnostic.

| Defence | Purpose |
| --- | --- |
| `ClassLabels` | Return argmax labels only; defeats score-based extraction |
| `GaussianNoise` | Add Gaussian noise to scores |
| `HighConfidence` | Zero out low-confidence predictions |
| `ReverseSigmoid` | Perturb scores while preserving ranking |
| `Rounded` | Round scores to a fixed precision |

## Trainer defences

Train-time defences that produce a more robust model.

| Trainer | Framework | Notes |
| --- | --- | --- |
| `AdversarialTrainer` | Any | Generic adversarial training wrapper |
| `AdversarialTrainerMadryPGD` | Any | Madry et al. PGD training |
| `AdversarialTrainerFBF` / `*PyTorch` | Any / PyTorch | Fast Better-than-Free |
| `AdversarialTrainerTRADES` / `*PyTorch` | Any / PyTorch | TRADES loss |
| `AdversarialTrainerAWP` / `*PyTorch` | Any / PyTorch | Adversarial Weight Perturbation |
| `AdversarialTrainerOAAT` / `*PyTorch` | Any / PyTorch | Oracle-Aligned AT |
| `AdversarialTrainerCertifiedPytorch` | PyTorch | Certified AT |
| `AdversarialTrainerCertifiedIBPPyTorch` | PyTorch | IBP-certified AT |
| `DPInstaHideTrainer` | Any | Differentially private InstaHide |

**Known limitation:** `AdversarialTrainerOAATPyTorch.normalize_concatenate_activations`
assumes **4D convolutional activations** `(N, C, H, W)`. Using it with
non-4D feature layers will raise an `IndexError`.

## Evasion detectors (`detector.evasion`)

| Detector | Framework | Modality | Notes |
| --- | --- | --- | --- |
| `BinaryInputDetector` | Any NN classifier | Any | Trains a second classifier on raw inputs |
| `BinaryActivationDetector` | Any NN classifier | Any | Needs a `get_activations` layer; detector's `input_shape` must match that layer's output shape |
| `BeyondDetectorPyTorch` | PyTorch | Image | Statistical anomaly detection |
| `SubsetScanningDetector` | Any | Any | Anomalous-activation scanning |

## Poison detectors (`detector.poison`)

| Detector | Framework | Modality | Notes |
| --- | --- | --- | --- |
| `ActivationDefence` | Any NN classifier with `get_activations` | Any | Clusters penultimate activations; activations are flattened internally so any activation rank (1D..4D) is supported |
| `SpectralSignatureDefense` | Any NN classifier with `get_activations` | Usually image | Flags outliers in top-singular-vector projection |
| `ProvenanceDefense` | Refittable classifier (typically scikit-learn) | Tabular | Needs per-sample provenance metadata |
| `RONIDefense` | Refittable classifier | Tabular / small models | Leave-one-in retraining; expensive for deep networks |

## Input-modality quick reference

Choosing a defence by input data type:

- **Images:** most preprocessors, all image-oriented trainers, and any
  poison / evasion detector that accepts neural-network classifiers.
- **Audio / time-series:** `Mp3Compression`, `Mp3CompressionPyTorch`,
  `Resample`, and (via their wrapped classifiers) generic detectors.
- **Video:** `VideoCompression`, `VideoCompressionPyTorch`.
- **Tabular:** `ProvenanceDefense`, `RONIDefense`, `GaussianAugmentation`,
  `LabelSmoothing`, and any postprocessor.
- **Modality-agnostic:** all postprocessors, `GaussianAugmentation`,
  `LabelSmoothing`, `ActivationDefence` (flattens activations so it
  works with any input rank).

## Pointers

- Defence-specific caveats live in each module's top-of-file docstring
  (e.g. `art/defences/detector/poison/activation_defence.py`,
  `art/defences/trainer/adversarial_trainer_oaat_pytorch.py`).
- For attack / defence evaluation guidance, see
  https://arxiv.org/abs/1902.06705 (Carlini et al., "On Evaluating
  Adversarial Robustness").
- Note that many defences have known limitations against adaptive
  attackers — see https://arxiv.org/abs/1905.13409 for a broad survey.
