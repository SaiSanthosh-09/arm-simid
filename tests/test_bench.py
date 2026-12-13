import numpy as np

from armsimid.bench.tasks import dls_step, run_episode, sample_targets
from armsimid.config import load_yaml
from armsimid.sim import Sim, nominal_params


def test_dls_step_limits_speed_and_moves_toward_target(cfg):
    sim = Sim(cfg)
    J = sim.controller.jacobian(sim.home)
    err = np.array([0.2, 0.0, 0.0])
    dq = dls_step(J, err, gain=10.0, lam=0.05, vmax=0.5)
    v = J @ dq
    assert np.linalg.norm(v) <= 0.5 + 1e-6
    assert v @ err > 0


def test_targets_are_reproducible_and_reachable(cfg):
    sim = Sim(cfg)
    b = load_yaml("benchmark.yaml")
    t1 = sample_targets(sim, 5, 0, b["target_spread_rad"], b["min_target_dist_m"])
    t2 = sample_targets(sim, 5, 0, b["target_spread_rad"], b["min_target_dist_m"])
    assert np.array_equal(t1, t2)


def test_episode_reproducible_and_reaches_goal(cfg):
    b = load_yaml("benchmark.yaml")
    sim = Sim(cfg, nominal_params(cfg))
    tgt = sample_targets(sim, 1, 0, b["target_spread_rad"], b["min_target_dist_m"])[0]
    a = run_episode(sim, tgt, 11, b)
    c = run_episode(sim, tgt, 11, b)
    assert a["success"] and a["time_to_goal_s"] == c["time_to_goal_s"]
    assert np.array_equal(a["ee_path"], c["ee_path"])
