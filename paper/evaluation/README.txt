Paper Monte Carlo evaluation
===========================

Entry point: paper/evaluation/monte_carlo.py
Report/export: paper/evaluation/report_monte_carlo.py
Expanded experiment: data/data/paper_mc_tracking_full_v2
Original subset: data/data/paper_mc_tracking_v1 (preserved and reused)

This experiment evaluates the existing asynchronous 29-DoF walking stack.
It does not alter the policy, robot, controller implementation, checkpoint,
or controller configuration files. There are 100 paired trials per reference:
fixed pose, figure-eight, waypoints, rounded square, hairpin, slalom,
stop-turn-go, and star (1600 individual episodes total). These are all EIGHT
reference modes in the current configuration; a ninth mode is not defined.
Legend/table labels are KCF and SI. Their full names, KCF-iCEM-MPC and
SI-iCEM-MPC, are kept in metadata and can be defined in the paper captions.

The manifest is specified before measuring outcomes. Each pair shares its
full initial state, reference parameters, duration, and sampler seed. Across
pairs we vary initial XY by +/-5 cm, yaw by +/-5 degrees, and reference speed
by +/-10%. Waypoints use inverse time scaling; fixed-pose acquisition scales
startup speed and uses a common 30 s horizon. The observer in trial_worker.py
does not change the controller or physics. Model/controller order is randomized
before the experiment. All
episodes run serially, avoiding competition between benchmark controllers
for the GPU. Sources, checkpoints, policy, environment, and exact settings
are recorded. A changed protected execution source/checkpoint stops the
experiment. Presentation-only exporter changes are versioned independently.
Original three-path cases, seeds, run names and outcomes are preserved.

This is a comparison of independently tuned end-to-end controllers.
KCF currently uses 3 iCEM iterations and SI uses 2; costs and warm-start
standard deviations also differ. It is not a model-only ablation or an
equal-computation comparison. A faster SI solve does not refute a hypothesis
that KCF improves tracking while meeting an empirically tested solve budget.

Outputs
-------
manifest.json: immutable case definitions, protocol, sources and revisions.
environment.json: software versions, CPU, GPU and operating system.
runner.log: batch log; individual launcher logs are beside it.
progress.json: number of processed runs and their compact result records.
interim/: explicitly preliminary CSV/JSON tables, LaTeX and timing plots.
final/: generated only after all 1600 episodes are complete and extracted.

Each data/data/mc_walk_v1_* or mc_walk_full_v2_* directory retains its plan, initial state,
launcher/controller/physics logs, evaluation_result.json, and
evaluation_data.npz. Compact data contains measured/reference trajectories,
commands, tracking errors, every completed solve timing and outcome, and
command-tick timing/reasons. Compact values are checked against their source
arrays and hashed before redundant generated full-state files are removed.
Full diagnostic traces are retained for replicate zero and failed episodes.
Verbose logs for later replicates are losslessly gzip-compressed and verified
after each trial, with checksums in compressed_logs.json.
Pre-existing recordings and figures are never removed.

Final exports include tracking_table.tex, runtime_table.tex, summary.json,
trial_metrics.csv, group_metrics.csv, solve_time.pdf, solve_time.png,
solve_time.gif and PNG animation frames. Use final/ for paper imports.
The bar reveal animation is illustrative, not an experimental time axis.

Statistical definitions
-----------------------
Position error is same-time Euclidean XY reference error. Heading error is
atan2(sin(delta yaw), cos(delta yaw)), in degrees. Per-episode RMSE is computed
from 100 Hz measurements after the smooth startup through the episode end.
No nearest-path projection, smoothing, or time warping is used.

Table entries are mean +/- SAMPLE standard deviation (ddof=1) across
per-episode RMSE values. Tracking summaries explicitly report how many trials
completed their full time horizon; falls are counted separately. A duration
completion count is not a collision-free or accurate-goal success claim.
Failed/truncated episodes remain in the raw data and outcome counts. Paired
bootstrap intervals use the pairs where both controllers completed the full
duration. Trial-to-trial SD is not the SD of individual tracking samples.

The bar height is the mean of per-episode MEAN completed worker times; its
error bars are the between-episode SD of those means. Worker time includes
handover prediction, trace preparation, optimization and completed GPU output.
Compilation/warmup occurs before physics and is excluded. All-solve p99,
maximum, fraction >20 ms, and request-to-completion latency are recorded
separately. The 20 ms line is the configured solve budget, not proof of a
hard real-time guarantee. The deployment scheduler can continue publishing
previously committed plan commands while a solve is in flight.

Execution
---------
Use the robot_sim environment with NVIDIA GPU and local TCP access:

  /home/subuntu/miniconda3/envs/robot_sim/bin/python -u \
    paper/evaluation/monte_carlo.py run data/data/paper_mc_tracking_full_v2

The runner holds a process lock and refuses a second runner for the same
experiment. Completed cases are reused without rerunning them. An unfinished
attempt is preserved for inspection rather than silently overwritten. A
finished case can be extracted on resume. Fewer than 650 MB free stops the
batch before starting a new episode. Use a fresh experiment name/directory
for changed numerical settings or sources.

Statistics can be regenerated without running physics:

  /home/subuntu/miniconda3/envs/robot_sim/bin/python \
    paper/evaluation/report_monte_carlo.py data/data/paper_mc_tracking_full_v2

Add --final only when the complete planned batch exists. The reporter refuses
to label a partial batch as final. Keep the computer awake and avoid other
GPU-heavy workloads during the experiment so the timing conditions remain
comparable.
