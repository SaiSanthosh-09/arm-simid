import numpy as np

from armsimid.sim import PlantParams, Sim, nominal_params


def hold(sim, steps=500):
    return sim.rollout(np.tile(sim.home, (steps, 1)))


def test_gravity_compensation_holds_pose(cfg):
    sim = Sim(cfg)
    out = hold(sim)
    assert np.abs(out["q"][-1] - sim.home).max() < 1e-4


def test_rollout_is_deterministic(cfg):
    p = nominal_params(cfg)
    p.q_noise_std, p.dq_noise_std = 1e-3, 1e-2
    sim = Sim(cfg, p)
    sp = np.tile(sim.home, (300, 1)) + 0.1 * np.sin(np.arange(300) / 20)[:, None]
    a, b = sim.rollout(sp, seed=3), sim.rollout(sp, seed=3)
    c = sim.rollout(sp, seed=4)
    assert np.array_equal(a["q"], b["q"])
    assert not np.array_equal(a["q"], c["q"])


def test_latency_changes_response(cfg):
    sp = np.tile(Sim(cfg).home, (400, 1))
    sp[100:, 0] += 0.2
    p0 = nominal_params(cfg)
    p3 = PlantParams(p0.damping, p0.frictionloss, p0.armature, latency_steps=3)
    a = Sim(cfg, p0).rollout(sp)["q"][:, 0]
    b = Sim(cfg, p3).rollout(sp)["q"][:, 0]
    assert np.abs(a - b).max() > 1e-4


def test_param_change_changes_tracking(cfg):
    sp = np.tile(Sim(cfg).home, (400, 1))
    sp[50:, 1] += 0.3
    p0 = nominal_params(cfg)
    p1 = PlantParams(p0.damping * 2, p0.frictionloss, p0.armature)
    assert np.abs(Sim(cfg, p0).rollout(sp)["q"] - Sim(cfg, p1).rollout(sp)["q"]).max() > 1e-3


def test_param_vector_roundtrip(cfg):
    p = nominal_params(cfg)
    q = PlantParams.from_vector(p.vector())
    assert np.allclose(p.damping, q.damping) and np.allclose(p.armature, q.armature)
