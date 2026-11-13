import numpy as np

from ultralytics.engine.sho.objective import build_yolo_objective
from ultralytics.engine.sho.sho import levy, sho


def test_sho_minimizes_sphere():
    best, position, convergence = sho(6, 8, -5, 5, 3, lambda value: np.sum(value**2), seed=7)

    assert best == convergence[-1]
    assert best <= convergence[0]
    assert position.shape == (3,)
    assert np.all(position >= -5)
    assert np.all(position <= 5)


def test_levy_step_is_scaled_by_s():
    # Eq. (2.9): Levy = s * w * sigma / |k|^(1/beta) with s = 0.01
    raw = levy((1000, 4), rng=np.random.default_rng(0), scale=1.0)
    scaled = levy((1000, 4), rng=np.random.default_rng(0))
    np.testing.assert_allclose(scaled, 0.01 * raw)


def test_sho_reports_every_iteration():
    history = []
    sho(
        6,
        4,
        -5,
        5,
        2,
        lambda value: np.sum(value**2),
        seed=1,
        on_iteration=lambda t, pop, fit: history.append((t, pop.shape, fit[0])),
    )
    assert [h[0] for h in history] == [0, 1, 2, 3, 4]
    assert all(h[1] == (6, 2) for h in history)
    assert all(a[2] >= b[2] for a, b in zip(history, history[1:]))  # best fitness never worsens


def test_batch_objective_matches_sequential():
    f = lambda value: float(np.sum(value**2))
    seq = sho(6, 4, -5, 5, 3, f, seed=3)
    bat = sho(6, 4, -5, 5, 3, None, seed=3, fobj_batch=lambda pop: [f(p) for p in pop])
    assert seq[0] == bat[0]
    np.testing.assert_array_equal(seq[1], bat[1])
    np.testing.assert_array_equal(seq[2], bat[2])


class _BoxMetrics:
    map = 0.75


class _Metrics:
    box = _BoxMetrics()


class _FakeModel:
    def __init__(self):
        self.calls = []

    def train(self, **kwargs):
        self.calls.append(kwargs)
        return _Metrics()


def test_yolo_objective_decodes_candidate():
    models = []

    def factory(path):
        model = _FakeModel()
        models.append((path, model))
        return model

    objective = build_yolo_objective(
        "model.pt", "data.yaml", {"lr0": (0.0, 1.0), "mosaic": (0.0, 1.0)}, 2, 320, model_factory=factory
    )
    assert objective(np.array([0.2, 0.8])) == 0.25
    assert models[0][0] == "model.pt"
    assert models[0][1].calls[0]["lr0"] == 0.2
    assert models[0][1].calls[0]["mosaic"] == 0.8
