# Results ledger

Append-only (§8.7): every run that *starts* appears here, winning or losing, and
deleting a row is an audit failure. Rows are written by
`mpinde.core.ledger.open_run` on context-manager exit; `status` is derived from
whether the run raised, never supplied by the caller.

The run directory named in each row is the source of truth and carries
`config.json`, `meta.json` and `metrics.json`. A `*` on the git column means the
worktree was dirty (or unreadable), i.e. the SHA does not determine the code.

`stage` says what the row is (§8.2): `pilot` rows are reduced-epoch go/no-go runs and
are never reported numbers; `final` rows are the graded, pre-registered cells the
paper tables read; `unstaged` means the author did not say, which is not the same as
`final`.

| started_utc | run_dir | method | system | seed | git | status | stage | metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-08-23T08:27:55Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-9f0f178cc3be-5 | NeuralSDE | double_well_2d | 5 | a8ba3b5* | ok | smoke | {"best_val_mse":0.009542708285152912,"brownian_stream":"train:<epoch>","brownian_val":"entropy=744551336,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.009947053156793118,"oos_mse_mc":0.0009815823286771774,"rel_mse":0.13547495825090058,"rel_mse_mc":0.013368766349763507},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.047419410198926926,"oos_mse_mc":0.004100563935935497,"rel_mse":0.31409649983288546,"rel_mse_mc":0.02716129849288801},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.010442052967846394,"oos_mse_mc":0.001010413863696158,"rel_mse":0.15228815815013755,"rel_mse_mc":0.014735997058707321},"f2_collapsed":0,"f2_fall":-0.04699530363082882,"f2_fall_stderr":0.00030949863712903997,"f2_half_lives":-0.09932316770385785,"f2_rho":0.7592917154768573,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7077913284301758,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6608052601416906,"g_norm_tail":0.7078005637725194,"g_norm_tail_over_floor":500.4905783712098,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
