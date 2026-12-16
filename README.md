# Experimental study of the spla OpenCL sparse-linear-algebra library on the Vortex RISC-V GPGPU

Coursework repository: configuration sweeps and wave-width experiments for the
`spla` library (PageRank, triangle counting, BFS, SSSP) on the Vortex RISC-V
GPGPU, using the cycle-accurate `simx` simulator, the Verilator-based `rtlsim`
(RTL) backend, and a real NVIDIA RTX 4050 Laptop GPU for cross-validation.

## Launch infrastructure (shared by all experiments)

| File | Purpose |
|---|---|
| `configure_vortex.py` | Rebuild Vortex for one trial config: edit `VX_config.toml`, re-run `configure`, incrementally build the chosen backend (simx/rtlsim); prints trial env exports |
| `run_vortex.sh` | Single-point runner: source env, rebuild or check config, export wave/wgs, dispatch algorithm (pr/tc/bfs/sssp), emit PERF |
| `vortex3_env.sh` | Driver environment (simx/rtlsim): paths, PoCL/ICD, `VORTEX_DRIVER`, locale |

Results are stored in an optuna SQLite study (`study.db`, local) and per-point
live logs; plots are generated from the study DB.

## Experiments and their artifacts

1. **k-sweep** — `sweep_wgs_test.py` + `plot_wgs_test.py`.
   Sweeps `k` (warps per work-group) × warps × threads × L2 with `wgs = k*threads`;
   discards `k > warps` (work-group exceeds the core's warp-slot capacity).
   Logs: `log_k_sweep_v3fix/`. Plot: `plots/vortex-pr-email-Enron_k_sweep_*.png`.
   Finding: optimum at `k=1` (work-group = one wave) for every warps group.

2. **Wave width (simx)** — `sweep_wave_frac.py` (pr) and `sweep_wave_algo.py`
   (tc/bfs/sssp), plots `plot_wave_frac.py` / `plot_wave_algo.py`.
   Sweeps `wave ∈ {T, T/2, T/4}` with `wgs = wave` on the k=1 optimal configs.
   Logs: `log_pr/`, `log_tc/`, `log_bfs/`, `log_sssp/`.
   Combined plot: `plots/wave_v3fix_all.png`.
   Finding: narrowing the wave gives no gain; full wave is optimal.

3. **Real GPU (NVIDIA RTX 4050)** — `sweep_nvidia_wave.py` + `plot_nvidia_wave.py`.
   Same wave protocol on real hardware (warp=32), metric = min of GPU-time laps.
   Logs: `log_nvidia/`. Plot: `plots/nvidia_wave_email-Enron.png`.
   Finding: confirms the simx conclusion (full wave optimal).

4. **RTL scalability** — `sweep_rtl_scal.py` + `plot_rtl_scal.py`.
   Runs the 5 k=1 optimal configs on `rtlsim` (Verilator) and on `simx` for the
   same matrix (minnesota), verifying correctness and basic scalability.
   Logs: `log_rtl/`. Plot: `plots/rtl_vs_simx.png` (RTL left, simx right).
   Finding: all points correct; simx matches RTL for pr/tc but overestimates
   bfs/sssp (~4x), a modeling divergence to localize.

## License

MIT — see `LICENSE`.
