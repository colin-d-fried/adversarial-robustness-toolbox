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
LAYER_SIZES = [INPUT_SHAPE[0], 8, NB_CLASSES]


# ---------------------------------------------------------------------------
# Forward / loss / update defined at module scope so the resulting classifier
# instance is picklable (local nested functions cannot be pickled by `pickle`).
# ---------------------------------------------------------------------------
def _forward(params, x):
    activation = x
    for w, b in params[:-1]:
        activation = jnp.maximum(0, jnp.dot(w, activation) + b)
    f_w, f_b = params[-1]
    logits = jnp.dot(f_w, activation) + f_b
    return logits - logsumexp(logits)


_predict_func = vmap(_forward, in_axes=(None, 0))


def _loss_func(params, x, y):
    preds = _predict_func(params, x)
    return -jnp.mean(preds * y)


@jit
def _update_func(params, x, y):
    grads = grad(_loss_func)(params, x, y)
    return [(w - 0.05 * dw, b - 0.05 * db) for (w, b), (dw, db) in zip(params, grads)]


def _random_init(m_in: int, n_out: int, key):
    w_key, b_key = random.split(key)
    w = random.normal(w_key, (n_out, m_in)) * 0.1
    b = random.normal(b_key, (n_out,)) * 0.1
    return w, b


def _build_classifier(seed: int = 0) -> JaxClassifier:
    """Return a tiny 2-layer MLP wrapped in ``JaxClassifier``."""
    keys = random.split(random.PRNGKey(seed), len(LAYER_SIZES) - 1)
    model = [_random_init(m, n, k) for m, n, k in zip(LAYER_SIZES[:-1], LAYER_SIZES[1:], keys)]
    return JaxClassifier(
        model=model,
        predict_func=_predict_func,
        loss_func=_loss_func,
        update_func=_update_func,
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


class TestClassGradient:
    def test_all_classes_shape(self, classifier, dataset):
        x, _ = dataset
        grads = classifier.class_gradient(x)
        assert grads.shape == (x.shape[0], NB_CLASSES, *INPUT_SHAPE)
        assert np.isfinite(grads).all()

    def test_single_int_label_shape(self, classifier, dataset):
        x, _ = dataset
        grads = classifier.class_gradient(x, label=1)
        assert grads.shape == (x.shape[0], 1, *INPUT_SHAPE)

    def test_per_sample_label_shape(self, classifier, dataset):
        x, _ = dataset
        labels = np.arange(x.shape[0]) % NB_CLASSES
        grads = classifier.class_gradient(x, label=labels)
        assert grads.shape == (x.shape[0], 1, *INPUT_SHAPE)

    def test_all_classes_matches_single_int(self, classifier, dataset):
        x, _ = dataset
        target = 2
        full = classifier.class_gradient(x)
        single = classifier.class_gradient(x, label=target)
        np.testing.assert_allclose(full[:, target : target + 1], single, atol=1e-5)

    def test_bad_label_shape_raises(self, classifier, dataset):
        x, _ = dataset
        with pytest.raises(ValueError):
            classifier.class_gradient(x, label=np.zeros((x.shape[0], 2)))


class TestComputeLoss:
    def test_returns_numpy_scalar(self, classifier, dataset):
        x, y = dataset
        loss = classifier.compute_loss(x=x, y=y)
        assert isinstance(loss, np.ndarray)
        assert loss.shape == ()
        assert np.isfinite(loss)

    def test_matches_manual_loss(self, classifier, dataset):
        x, y = dataset
        loss = float(classifier.compute_loss(x=x, y=y))
        preds = classifier.predict(x)
        manual = -float(np.mean(preds * y))
        np.testing.assert_allclose(loss, manual, atol=1e-5)


class TestSave:
    def test_save_creates_model_file(self, classifier, tmp_path):
        filename = "jax_model"
        classifier.save(filename=filename, path=str(tmp_path))
        assert (tmp_path / (filename + ".model")).exists()

    def test_save_creates_nested_directories(self, classifier, tmp_path):
        filename = "jax_model"
        nested = tmp_path / "does" / "not" / "exist"
        classifier.save(filename=filename, path=str(nested))
        assert (nested / (filename + ".model")).exists()


class TestPickle:
    """Exercise ``__getstate__`` / ``__setstate__`` directly.

    Full ``pickle.dumps`` of a ``JaxClassifier`` round-trip requires the user's
    ``predict_func``, ``loss_func``, and ``update_func`` to be defined at module
    top level so pickle can reach them by qualified name. Users with closures
    should reach for ``cloudpickle`` or ``dill``. Here we verify just the state
    machinery so the contract is pinned without constraining how users build the
    classifier.
    """

    def test_getstate_converts_model_to_numpy(self, classifier):
        state = classifier.__getstate__()
        assert "_model" in state
        for layer in state["_model"]:
            for param in layer:
                assert isinstance(param, np.ndarray)

    def test_setstate_restores_predictions(self, classifier, dataset):
        x, _ = dataset
        before = classifier.predict(x)

        state = classifier.__getstate__()

        # Build an uninitialized instance and restore from state.
        restored = JaxClassifier.__new__(JaxClassifier)
        restored.__setstate__(state)

        after = restored.predict(x)
        np.testing.assert_allclose(before, after, atol=1e-5)
        assert restored.nb_classes == classifier.nb_classes
        assert restored.input_shape == classifier.input_shape

    def test_setstate_rehydrates_to_jax_arrays(self, classifier):
        import jax.numpy as _jnp

        state = classifier.__getstate__()
        restored = JaxClassifier.__new__(JaxClassifier)
        restored.__setstate__(state)
        for layer in restored.model:
            for param in layer:
                # jax arrays duck-type as jnp.ndarray / jax.Array
                assert isinstance(param, (_jnp.ndarray, type(_jnp.zeros(1))))


class TestFitGenerator:
    def test_fit_generator_reduces_loss(self, dataset):
        from art.data_generators import NumpyDataGenerator

        clf = _build_classifier(seed=4)
        x, y = dataset

        gen = NumpyDataGenerator(x, y, batch_size=4, drop_remainder=False, shuffle=False)

        # NumpyDataGenerator exposes batches via __next__ — wrap it in a minimal
        # DataGenerator subclass so get_batch() cycles through batches.
        from art.data_generators import DataGenerator

        class _CyclicBatchGen(DataGenerator):
            def __init__(self, inner):
                super().__init__(size=inner.size, batch_size=inner.batch_size)
                self._inner = inner
                self._index = 0

            def get_batch(self):
                # Round-robin through batches
                n = self._inner.batches_per_epoch
                start = (self._index % n) * self._inner.batch_size
                end = start + self._inner.batch_size
                self._index += 1
                return self._inner.x[start:end], self._inner.y[start:end]

        wrapped = _CyclicBatchGen(gen)

        def cross_entropy(clf_):
            preds = clf_.predict(x)
            return -float(np.mean(np.sum(preds * y, axis=1)))

        loss_before = cross_entropy(clf)
        clf.fit_generator(wrapped, nb_epochs=20)
        loss_after = cross_entropy(clf)
        assert loss_after < loss_before


class TestGetActivationsNotImplemented:
    """get_activations stays NotImplementedError because the functional JAX model
    represented as a list of parameters has no generic layer-index surface."""

    def test_get_activations_raises_with_explanatory_message(self, classifier, dataset):
        x, _ = dataset
        with pytest.raises(NotImplementedError, match="functional"):
            classifier.get_activations(x, layer=0, batch_size=4)


class TestMetadata:
    def test_nb_classes(self, classifier):
        assert classifier.nb_classes == NB_CLASSES

    def test_input_shape(self, classifier):
        assert classifier.input_shape == INPUT_SHAPE

    def test_callables_exposed(self, classifier):
        assert callable(classifier.predict_func)
        assert callable(classifier.loss_func)
        assert callable(classifier.update_func)
