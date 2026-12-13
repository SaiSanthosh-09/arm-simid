# Robotic Manipulator Sim-to-Real System Identification & Benchmarking Pipeline

MuJoCo · ROS2 (Jazzy) · Python · NumPy · SciPy · Linux

A complete pipeline that

1. simulates a Franka Panda (7-DOF, from MuJoCo Menagerie) under joint-space control,
2. collects excitation logs from a "real" robot (a hidden, perturbed plant with command latency and sensor noise),
3. **validates and ingests** the logs into one standard Parquet schema,
4. **identifies** damping, friction and armature (plus command latency) with `scipy.optimize.least_squares`,
5. runs a **reproducible reaching benchmark** and quantifies the **sim-to-real gap** for the nominal vs identified model,
6. wraps the controller in a **3-node ROS2 pipeline** and measures **control-loop timing** (default scheduler vs SCHED_FIFO, idle vs loaded).

## Scope (read this first)

There is no physical arm. The "real" robot is a perturbed simulated plant whose true parameters are hidden from the identification code and used only for evaluation. The pipeline accepts real logs (CSV with the documented columns, or a rosbag2) without code changes, but it has only been run on the simulated "real" robot.

## Results

Everything is seeded, so reruns reproduce these numbers (reproduced on Ubuntu 24.04 under WSL2). Plots and tables are in `docs/my_results/`.

| Metric | Nominal model | Identified model |
|---|---|---|
| Held-out position RMSE (mean over joints) | 0.0029 rad | 0.0003 rad (-90%) |
| Mean parameter error vs hidden truth: damping / friction / armature | 30.5% / 31.1% / 23.7% | 4.4% / 2.1% / 5.4% |
| Reaching: end-effector path RMSE vs "real" | 2.15 mm | 0.27 mm (-87%) |
| Reaching: mean abs time-to-goal gap vs "real" | 0.124 s | 0.022 s |

Latency was recovered as 2 steps (4 ms) against a true 3 steps (6 ms), so latency is only identifiable to about +-1 step with this excitation. Benchmark success rate is 100% in all conditions (the task saturates), so the gap metrics are the informative ones.

## Control-loop timing (500 Hz, WSL2)

Under `stress-ng` load, with the loop pinned to one core, SCHED_FIFO priority 80 vs the default scheduler:

| Loop | Run | Missed deadlines (default -> FIFO) | p99 period error (default -> FIFO) |
|---|---|---|---|
| Plain Python | 1 | 6.1% -> 1.2% | 3,977 -> 1,928 us |
| Plain Python | 2 | 10.9% -> 2.7% | 12,505 -> 2,802 us |
| ROS2 (3 nodes) | 1 | 27.8% -> 2.9% | 5,983 -> 3,061 us |
| ROS2 (3 nodes) | 2 | 35.4% -> 7.9% | 9,948 -> 5,491 us |

- With no load, SCHED_FIFO showed no consistent benefit (p99 about 290-340 us in both cases).
- p99.9 did not improve consistently, so it is not claimed.
- ROS2 adds timing overhead when idle (p99 about 420 us vs 290 us for the plain loop).
- Each case is one run. Absolute numbers vary a lot between runs on WSL2.
- **Intermittent stall:** many ROS2 runs contained one pause of about 0.7-2 s. In every instrumented case both the sim and controller nodes froze at the same instant with near-zero CPU use, with garbage collection disabled and with shared-memory transport disabled. That pattern is consistent with a hypervisor-level pause in WSL2, though it is not proven. Only percentile and missed-deadline metrics are used for runs that contain a stall; mean, std and max are not reported.
- This compares scheduler policies on the stock WSL2 kernel. It is **not** a PREEMPT_RT comparison.

## Quick start

```bash
git clone https://github.com/SaiSanthosh-09/arm-simid.git && cd arm-simid
python3 -m venv .venv && source .venv/bin/activate
./scripts/setup_menagerie.sh              # downloads the robot models
pip install -e ".[dev]"
make all                                  # collect -> ingest -> sysid -> bench (~5 min, CPU only)
make test                                 # 24 tests
```

Outputs: `results/sysid/` (plots + `sysid_result.json`), `results/benchmark/` (`summary.md`, `episodes.csv`, `run_meta.json` with git commit and config hash).

## Commands

| Command | What it does |
|---|---|
| `armsimid collect` | generates 6 fit + 3 held-out excitation trajectories (multisine, chirp, smooth steps) and runs them on the hidden "real" robot, writing raw CSVs to `data/raw/real/` |
| `armsimid ingest` | validates every CSV and writes Parquet to `data/parquet/` (a bad log raises and writes nothing) |
| `armsimid ingest-csv FILE [--degrees]` | same, for any external log |
| `armsimid sysid` | latency search + least-squares fit on the fit set; evaluation on the held-out set only |
| `armsimid bench` | 50 reaching episodes x 3 conditions, fixed seeds |
| `armsimid jitter-run --label L [--rt 80] [--cpu 1]` | non-ROS 500 Hz loop timing measurement |
| `armsimid jitter-plot results/jitter/*.csv` | table (p99, p99.9, max, missed deadlines) + histogram |
| `armsimid export-traj` | writes a trajectory `.npz` for the ROS2 controller node |

## Raw log format (for your own data)

CSV with columns `timestamp` [s], then `q_0..q_6` [rad], `dq_0..dq_6` [rad/s], `tau_0..tau_6` [Nm], `cmd_0..cmd_6` [rad setpoints]. The validators check: required columns, one episode per file, finite values, strictly increasing timestamps, sample rate within 2% of 500 Hz, no gaps > 2.5 periods, radians not degrees, joint limits, dq consistent with d(q)/dt, frame label.

## Timing study and ROS2

Plain loop (needs sudo only for SCHED_FIFO):

```bash
sudo apt install stress-ng
KERNEL_TAG=wsl2 DURATION=60 CPU=1 ./scripts/jitter_matrix.sh
python3 -m armsimid.cli jitter-plot results/jitter/wsl2_*.csv
```

ROS2 (tested on Ubuntu 24.04 with ROS2 Jazzy, `ros-jazzy-ros-base`):

```bash
source /opt/ros/jazzy/setup.bash && source .venv/bin/activate
ROS_DISTRO=jazzy ./scripts/run_ros2_demo.sh ros2_normal 0 -1      # label, SCHED_FIFO prio, cpu
python3 -m armsimid.cli jitter-plot results/jitter/ros2_*.csv
```

The ROS2 controller writes the same CSV format as the plain loop, so both appear on one plot. Set `ARMSIMID_DISABLE_GC=1` to disable garbage collection in the controller node. Stalls longer than 50 ms are logged as `STALL` warnings with CPU time used, to tell a busy process from a frozen one.

`scripts/jitter_matrix.sh` accepts `KERNEL_TAG=rt` for running the same matrix on a PREEMPT_RT kernel, but no PREEMPT_RT results are included in this repo.

## Repo layout

configs/ robot.yaml, sysid.yaml, benchmark.yaml, jitter.yaml
src/armsimid/
  sim.py Controller + Sim (latency, noise, params)
  real_robot.py hidden perturbed plant
  data/ schema, validators, ingest (CSV, rosbag2)
  sysid/ excitation, fit (least_squares), run (collect/ingest/identify/evaluate)
  bench/ tasks (DLS IK), runner (reproducible), jitter
  plots.py, cli.py
ros2_ws/src/arm_simid_ros/ sim_node, controller_node, logger_node, launch file
scripts/ setup, run_all, jitter_matrix, run_ros2_demo
tests/ 24 tests incl. corrupted-log tests for the validators
docs/ architecture.md, my_results/


## Limitations

- No physical hardware. Sim-to-real here means a nominal model vs a perturbed model with latency and noise.
- Link masses and inertias are not identified (they are shared between nominal and "real"). Damping, Coulomb friction, armature and latency are.
- Latency is identifiable to about +-1 control step with this excitation.
- Benchmark success rate saturates at 100%; the gap metrics are the informative ones.
- Timing results come from WSL2, one run per case, and depend on the machine and load. ROS2 results are affected by the intermittent stall described above.
- The ROS2 logs are used for the pipeline and timing demonstrations, not for the identification fit.
