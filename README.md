# Robotic Manipulator Simulation & Sim-to-Real Benchmarking Pipeline

MuJoCo · ROS2 · Python · NumPy · SciPy · Linux (PREEMPT_RT)

A complete pipeline that
1. simulates a Franka Panda (7-DOF, from MuJoCo Menagerie) under joint-space control,
2. collects excitation logs from a "real" robot (a hidden, perturbed plant with command latency and sensor noise),
3. **validates and ingests** the logs into one standard Parquet schema,
4. **identifies** damping, friction and armature (plus command latency) with `scipy.optimize.least_squares`,
5. runs a **reproducible reaching benchmark** and quantifies the **sim-to-real gap** for the nominal vs identified model,
6. wraps the loop in **ROS2** nodes and measures **control-loop jitter** on normal Linux vs PREEMPT_RT, idle vs loaded.

> **Honesty note (put this in your resume/interview answer):** there is no physical arm. The "real" robot is a perturbed simulated plant whose true parameters are hidden from the identification code and used only for evaluation. The pipeline is written so that real logs (CSV with the documented columns, or a rosbag2) drop in with no code change.

## Reference results (my run; yours should match closely because everything is seeded)

| Metric | Nominal model | Identified model |
|---|---|---|
| Held-out position RMSE (mean over joints) | 0.0029 rad | 0.0003 rad (**-90%**) |
| Mean parameter error vs hidden truth: damping / friction / armature | 30.5% / 31.1% / 23.7% | 4.4% / 2.1% / 5.4% |
| Reaching: EE path RMSE vs "real" | 2.15 mm | 0.27 mm (**-87%**) |
| Reaching: mean abs time-to-goal gap vs "real" | 0.124 s | 0.022 s |

Latency was recovered as 2 steps (4 ms) against a true 3 steps (6 ms): latency is only weakly observable here, so expect ±1 step. Success rate is 100% in all conditions (the task saturates), so the gap metrics are the informative ones. Plots and tables from this run are in `docs/reference_results/`.

## Quick start

```bash
git clone <your-repo> arm-simid && cd arm-simid
python3 -m venv .venv && source .venv/bin/activate
./scripts/setup_menagerie.sh              # downloads the robot models
pip install -e ".[dev]"
make all                                  # collect -> ingest -> sysid -> bench   (~3 min, CPU only)
make test                                 # 24 tests
```

Outputs: `results/sysid/` (plots + `sysid_result.json`), `results/benchmark/` (`summary.md`, `episodes.csv`, `run_meta.json` with git commit and config hash).

## Commands

| Command | What it does |
|---|---|
| `armsimid collect` | generates 6 fit + 3 held-out excitation trajectories (multisine, chirp, smooth steps) and runs them on the hidden "real" robot, writing raw CSVs to `data/raw/real/` |
| `armsimid ingest` | validates every CSV and writes Parquet to `data/parquet/` (a bad log raises and writes nothing) |
| `armsimid ingest-csv FILE [--degrees]` | same, for any external log you bring |
| `armsimid sysid` | latency search + least-squares fit on the fit set; evaluation on the held-out set only |
| `armsimid bench` | 50 reaching episodes x 3 conditions, fixed seeds |
| `armsimid jitter-run --label L [--rt 80] [--cpu 2]` | non-ROS 500 Hz loop jitter measurement |
| `armsimid jitter-plot results/jitter/*.csv` | table (p99, p99.9, max, missed deadlines) + histogram |
| `armsimid export-traj` | writes a trajectory `.npz` for the ROS2 controller node |

## Raw log format (for your own data)

CSV with columns `timestamp` [s], then `q_0..q_6` [rad], `dq_0..dq_6` [rad/s], `tau_0..tau_6` [Nm], `cmd_0..cmd_6` [rad setpoints]. The validators check: required columns, one episode per file, finite values, strictly increasing timestamps, sample rate within 2% of 500 Hz, no gaps > 2.5 periods, radians-not-degrees, joint limits, dq consistent with d(q)/dt, frame label.

## Jitter study (Day 6)

Without ROS (works anywhere, needs sudo only for SCHED_FIFO):

```bash
sudo apt install stress-ng
KERNEL_TAG=normal ./scripts/jitter_matrix.sh      # on the stock kernel
# reboot into your PREEMPT_RT kernel, then:
KERNEL_TAG=rt     ./scripts/jitter_matrix.sh
python3 -m armsimid.cli jitter-plot results/jitter/*.csv
```

With ROS2 (Ubuntu 22.04 + Humble, or 24.04 + Jazzy):

```bash
ROS_DISTRO=humble ./scripts/run_ros2_demo.sh ros2_normal 0 -1      # label, SCHED_FIFO prio, cpu
sudo -E bash -c 'ROS_DISTRO=humble ./scripts/run_ros2_demo.sh ros2_fifo 80 2'
python3 -m armsimid.cli jitter-plot results/jitter/ros2_*.csv
```

The ROS2 node writes the same CSV format as the non-ROS loop, so both appear on one plot.

## Repo layout

```
configs/            robot.yaml, sysid.yaml, benchmark.yaml, jitter.yaml
src/armsimid/
  sim.py            Controller + Sim (latency, noise, params)
  real_robot.py     hidden perturbed plant
  data/             schema, validators, ingest (CSV, rosbag2)
  sysid/            excitation, fit (least_squares), run (collect/ingest/identify/evaluate)
  bench/            tasks (DLS IK), runner (reproducible), jitter
  plots.py, cli.py
ros2_ws/src/arm_simid_ros/   sim_node, controller_node, logger_node, launch file
scripts/            setup, run_all, jitter_matrix, run_ros2_demo
tests/              24 tests incl. corrupted-log tests for the validators
docs/               architecture.md, reference_results/
```

## Limitations (say these before an interviewer asks)

- No physical hardware. Sim-to-real here means nominal model vs a perturbed model with latency/noise.
- Link masses and inertias are not identified (they are shared between nominal and "real"). Damping, Coulomb friction, armature and latency are.
- Latency is only identifiable to about ±1 control step with this excitation.
- Benchmark success rate saturates at 100%; use the gap metrics.
- The ROS2 package was written against Humble/Jazzy APIs but not executed in the environment where this repo was authored; the library code behind it (controller, jitter recording, ingest) is tested. Expect to fix small launch/QoS details on first run.
- Jitter numbers depend entirely on your machine, kernel and load; report them with `uname -r` and core count.

## Resume entry

**Robotic Manipulator Sim-to-Real System Identification & Benchmarking Pipeline** | MuJoCo, ROS2, Python, NumPy, SciPy, Linux (PREEMPT_RT)
- Built a MuJoCo (Franka Panda) closed-loop simulation with a validated Parquet data pipeline (schema, unit/timestamp/limit checks, 24 pytest tests including corrupted-log cases).
- Identified joint damping, friction, armature and command latency via bounded least-squares on chirp/multisine data, cutting held-out position RMSE by **90%** and parameter error from ~30% to ~2-5% against hidden ground truth.
- Built a seeded, versioned (git hash + config hash) reaching benchmark; identification cut the end-effector sim-to-real gap from **2.15 mm to 0.27 mm** (-87%).
- Wrapped the controller in ROS2 nodes and measured 500 Hz loop jitter on stock vs PREEMPT_RT Linux under stress-ng load (fill in: p99 X us -> Y us).
