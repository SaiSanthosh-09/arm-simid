# Architecture

```mermaid
flowchart LR
  subgraph Sim["armsimid.sim"]
    C[Controller<br/>PD + gravity comp] --> L[Latency line<br/>N steps]
    L --> P[MuJoCo plant<br/>damping, frictionloss, armature]
    P --> S[Sensor<br/>noise]
    S --> C
  end

  R[("Real robot<br/>(hidden perturbed plant)")] -- excitation setpoints --> CSV[raw CSV logs]
  CSV --> ING[ingest + validators<br/>schema, units, timestamps, limits]
  ING --> PQ[(Parquet<br/>standard schema)]
  PQ --> ID[sysid: latency grid +<br/>scipy least_squares]
  N[Nominal params] --> ID
  ID --> IP[Identified params]
  IP --> B[Benchmark harness<br/>reach 50 targets, fixed seeds]
  N --> B
  R --> B
  B --> G[Sim-to-real gap<br/>nominal vs identified]

  subgraph ROS2["arm_simid_ros (ROS2)"]
    SN[sim_node] -- /joint_states --> CN[controller_node<br/>500 Hz, jitter log]
    CN -- /joint_cmd --> SN
    SN --> LN[logger_node / rosbag2]
  end
  LN --> ING
  CN --> J[jitter CSV] --> JP[jitter-plot<br/>default vs SCHED_FIFO, idle vs load]
```

## Key design decisions

| Decision | Why |
|---|---|
| Torque-driven plant with an explicit PD controller outside MuJoCo | The identified parameters (damping, friction, armature) are not masked by high actuator gains, and the logged torque is the controller's output. |
| Identification by closed-loop replay of logged setpoints | The controller is known; only the plant is unknown. Replaying setpoints through the same controller gives a clean residual. |
| Latency by grid search, continuous parameters by `least_squares` | Latency is an integer number of control steps (not differentiable); alternate the two for 3 rounds. |
| Train/validation split by trajectory | All reported errors are on trajectories never used for fitting. |
| "Real" robot truth stored in `data/hidden/` | Only `collect` and the final evaluation read it. The fit code cannot see it. |
| Same seeds and targets across conditions | Per-episode paired comparison to the "real" run; reruns are bit-identical. |
| Sim-time header stamps in ROS2 | Logs are uniformly sampled even if wall-clock jitter is bad, so jitter is measured separately in the controller node. |
