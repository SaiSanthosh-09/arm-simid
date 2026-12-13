import numpy as np

from armsimid.sim import PlantParams, Sim, nominal_params
from armsimid.sysid.excitation import make_trajectory
from armsimid.sysid.fit import Trajectory, identify, rmse_per_joint


def test_excitation_respects_limits(cfg):
    sim = Sim(cfg)
    rng = np.random.default_rng(0)
    for kind in ("multisine", "chirp", "steps"):
        sp = make_trajectory(kind, rng, sim.home, sim.q_lo, sim.q_hi, 4.0, 500, margin=0.15)
        assert sp.shape == (2000, 7)
        assert (sp >= sim.q_lo + 0.15 - 1e-9).all() and (sp <= sim.q_hi - 0.15 + 1e-9).all()
        assert np.abs(sp[0] - sim.home).max() < 1e-6  # smooth start at home


def test_identification_reduces_error_on_synthetic_truth(cfg):
    """Tiny end-to-end identification: truth differs from nominal in damping/friction only."""
    sim = Sim(cfg)
    nom = nominal_params(cfg)
    truth = PlantParams(nom.damping * 1.8, nom.frictionloss * 1.5, nom.armature)
    rng = np.random.default_rng(1)
    trajs = []
    for kind in ("multisine", "chirp"):
        sp = make_trajectory(kind, rng, sim.home, sim.q_lo, sim.q_hi, 3.0, 500)
        sim.set_params(truth)
        out = sim.rollout(sp)
        trajs.append(Trajectory(kind, sp, out["q"], out["dq"]))
    fit_cfg = {"fit": {"latency_grid": [0], "rounds": 1, "max_nfev": 8, "diff_step": 0.03,
                       "sigma_q": 0.005, "sigma_dq": 0.05, "reg_weight": 0.0,
                       "lower_scale": 0.1, "upper_scale": 5.0}}
    res = identify(sim, trajs, nom, fit_cfg, log=lambda *_: None)
    before, after = rmse_per_joint(sim, nom, trajs).mean(), rmse_per_joint(sim, res["params"], trajs).mean()
    assert after < 0.5 * before
