"""
Module implementing train-based defences against adversarial attacks.

These trainers wrap an ART classifier and augment/modify the training
loop to produce a more robust model. All trainers expect a classifier
that implements ``fit`` and ``loss_gradient``; framework-specific
variants (``*PyTorch``) additionally require a ``PyTorchClassifier``.

Framework support
-----------------
- Framework-agnostic (any ART classifier):
  ``AdversarialTrainer``, ``AdversarialTrainerMadryPGD``,
  ``AdversarialTrainerFBF``, ``AdversarialTrainerTRADES``,
  ``AdversarialTrainerAWP``, ``AdversarialTrainerOAAT``,
  ``DPInstaHideTrainer``.
- PyTorch-only:
  ``AdversarialTrainerCertifiedPytorch``,
  ``AdversarialTrainerCertifiedIBPPyTorch``,
  ``AdversarialTrainerFBFPyTorch``,
  ``AdversarialTrainerTRADESPyTorch``,
  ``AdversarialTrainerAWPPyTorch``,
  ``AdversarialTrainerOAATPyTorch``.

Known activation-shape constraint: ``AdversarialTrainerOAATPyTorch``
assumes convolutional 4D activation tensors ``(N, C, H, W)`` in
``normalize_concatenate_activations``. Other trainers do not inspect
activation shape.
"""

from art.defences.trainer.trainer import Trainer
from art.defences.trainer.adversarial_trainer import AdversarialTrainer
from art.defences.trainer.certified_adversarial_trainer_pytorch import AdversarialTrainerCertifiedPytorch
from art.defences.trainer.ibp_certified_trainer_pytorch import AdversarialTrainerCertifiedIBPPyTorch
from art.defences.trainer.adversarial_trainer_madry_pgd import AdversarialTrainerMadryPGD
from art.defences.trainer.adversarial_trainer_fbf import AdversarialTrainerFBF
from art.defences.trainer.adversarial_trainer_fbf_pytorch import AdversarialTrainerFBFPyTorch
from art.defences.trainer.adversarial_trainer_trades import AdversarialTrainerTRADES
from art.defences.trainer.adversarial_trainer_trades_pytorch import AdversarialTrainerTRADESPyTorch
from art.defences.trainer.adversarial_trainer_awp import AdversarialTrainerAWP
from art.defences.trainer.adversarial_trainer_awp_pytorch import AdversarialTrainerAWPPyTorch
from art.defences.trainer.adversarial_trainer_oaat import AdversarialTrainerOAAT
from art.defences.trainer.adversarial_trainer_oaat_pytorch import AdversarialTrainerOAATPyTorch
from art.defences.trainer.dp_instahide_trainer import DPInstaHideTrainer
