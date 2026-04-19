"""
Self-contained tests for `art.experimental.estimators.classification.jax.JaxClassifier`.

Unlike ``tests/estimators/classification/test_jax.py`` these tests do not depend on the
MNIST fixture machinery: they build a tiny 2-layer MLP with a synthetic dataset so they
can be run directly with ``pytest tests/experimental/estimators/classification/test_jax_classifier.py``
and act as an easy smoke check for the experimental JaxClassifier.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax import grad, jit, random, vmap  # noqa: E402
from jax.scipy.special import logsumexp  # noqa: E402

from art.experimental.estimators.classification.jax import JaxClassifier  # noqa: E402


INPUT_SHAPE = (4,)
NB_CLASSES = 3


def _build_classifier(seed: int = 0) -> JaxClassifier:
    """Return a tiny 2-layer MLP wrapped in ``JaxClassifier``."""
    layer_sizes = [INPUT_SHAPE[0], 8, NB_CLASSES]

    def random_init(m_in: int, n_out: int, key):
        w_key, b_key = random.split(key)
        w = random.normal(w_key, (n_out, m_in)) * 0.1
        b = random.normal(b_key, (n_out,)) * 0.1
        return w, b

    keys = random.split(random.PRNGKey(seed), len(layer_sizes) - 1)
    model = [random_init(m, n, k) for m, n, k in zip(layer_sizes[:-1], layer_sizes[1:], keys)]

    def forward(params, x):
        activation = x
        for w, b in params[:-1]:
            activation = jnp.maximum(0, jnp.dot(w, activation) + b)
        f_w, f_b = params[-1]
        logits = jnp.dot(f_w, activation) + f_b
        return logits - logsumexp(logits)

    predict_func = vmap(forward, in_axes=(None, 0))

    def loss_func(params, x, y):
        preds = predict_func(params, x)
        return -jnp.mean(preds * y)

    @jit
    def update_func(params, x, y):
        grads = grad(loss_func)(params, x, y)
        return [(w - 0.05 * dw, b - 0.05 * db) for (w, b), (dw, db) in zip(params, grads)]

    return JaxClassifier(
        model=model,
        predict_func=predict_func,
        loss_func=loss_func,
        update_func=update_func,
        input_shape=INPUT_SHAPE,
        nb_classes=NB_CLASSES,
    )


def _make_dataset(n: int = 16, seed: int = 1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, *INPUT_SHAPE)).astype(np.float32)
    # Deterministic labels based on the argmax of a fixed linear projection
    w = rng.normal(size=(INPUT_SHAPE[0], NB_CLASSES))
    logits = x @ w
    labels = np.argmax(logits, axis=1)
    y = np.eye(NB_CLASSES, dtype=np.float32)[labels]
    return x, y


@pytest.fixture(scope="module")
def classifier():
    return _build_classifier()


@pytest.fixture(scope="module")
def dataset():
    return _make_dataset()


class TestPredict:
    def test_output_shape_matches_batch_and_classes(self, classifier, dataset):
        x, _ = dataset
        preds = classifier.predict(x)
        assert preds.shape == (x.shape[0], NB_CLASSES)

    def test_log_probs_sum_to_zero_logspace(self, classifier, dataset):
        x, _ = dataset
        preds = classifier.predict(x)
        # forward returns log-softmax, so exp should sum to 1
        np.testing.assert_allclose(np.exp(preds).sum(axis=1), np.ones(x.shape[0]), atol=1e-5)

    def test_small_batch_size_matches_full_batch(self, classifier, dataset):
        x, _ = dataset
        full = classifier.predict(x)
        small = classifier.predict(x, batch_size=4)
        np.testing.assert_allclose(full, small, atol=1e-6)


class TestFit:
    def test_fit_reduces_loss(self, dataset):
        clf = _build_classifier(seed=2)
        x, y = dataset

        def cross_entropy(clf_):
            preds = clf_.predict(x)
            # preds is already log-softmax
            return -float(np.mean(np.sum(preds * y, axis=1)))

        loss_before = cross_entropy(clf)
        clf.fit(x, y, batch_size=4, nb_epochs=20)
        loss_after = cross_entropy(clf)

        assert loss_after < loss_before, f"Expected loss to drop, got before={loss_before}, after={loss_after}"

    def test_fit_updates_model_parameters(self, dataset):
        clf = _build_classifier(seed=3)
        x, y = dataset
        before = [np.asarray(w).copy() for (w, _) in clf.model]
        clf.fit(x, y, batch_size=8, nb_epochs=1)
        after = [np.asarray(w) for (w, _) in clf.model]
        assert any(not np.allclose(b, a) for b, a in zip(before, after))


class TestLossGradient:
    def test_gradient_shape_matches_input(self, classifier, dataset):
        x, y = dataset
        grads = classifier.loss_gradient(x, y)
        assert grads.shape == x.shape

    def test_gradient_nonzero_on_average(self, classifier, dataset):
        x, y = dataset
        grads = classifier.loss_gradient(x, y)
        assert float(np.linalg.norm(grads)) > 0.0

    def test_gradient_is_finite(self, classifier, dataset):
        x, y = dataset
        grads = classifier.loss_gradient(x, y)
        assert np.isfinite(grads).all()


class TestNotImplementedMethods:
    """Document the current experimental API surface.

    These methods currently raise ``NotImplementedError`` and are tracked by
    Phase 3.4 for implementation. The tests here pin the documented behavior so that
    the surface contract cannot regress silently.
    """

    def test_fit_generator_raises(self, classifier):
        with pytest.raises(NotImplementedError):
            classifier.fit_generator(generator=None, nb_epochs=1)

    def test_class_gradient_raises(self, classifier, dataset):
        x, _ = dataset
        with pytest.raises(NotImplementedError):
            classifier.class_gradient(x)

    def test_get_activations_raises(self, classifier, dataset):
        x, _ = dataset
        with pytest.raises(NotImplementedError):
            classifier.get_activations(x, layer=0, batch_size=4)

    def test_save_raises(self, classifier, tmp_path):
        with pytest.raises(NotImplementedError):
            classifier.save(filename="jax_model", path=str(tmp_path))

    def test_compute_loss_raises(self, classifier, dataset):
        x, y = dataset
        with pytest.raises(NotImplementedError):
            classifier.compute_loss(x=x, y=y)


class TestMetadata:
    def test_nb_classes(self, classifier):
        assert classifier.nb_classes == NB_CLASSES

    def test_input_shape(self, classifier):
        assert classifier.input_shape == INPUT_SHAPE

    def test_callables_exposed(self, classifier):
        assert callable(classifier.predict_func)
        assert callable(classifier.loss_func)
        assert callable(classifier.update_func)
