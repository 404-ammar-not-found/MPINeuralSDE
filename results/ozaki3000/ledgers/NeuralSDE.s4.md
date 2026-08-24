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
| 2026-08-23T07:51:01Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-02987973aea4-4 | NeuralSDE | double_well_2d | 4 | a8ba3b5* | ok | smoke | {"best_val_mse":0.006250332575291395,"brownian_stream":"train:<epoch>","brownian_val":"entropy=792043338,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.008590605109930038,"oos_mse_mc":0.0008439137600362301,"rel_mse":0.11667576672395323,"rel_mse_mc":0.011461856785729316},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.034515321254730225,"oos_mse_mc":0.00312589923851192,"rel_mse":0.2286870157267913,"rel_mse_mc":0.02071116590613911},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.011190519668161869,"oos_mse_mc":0.0010845537763088942,"rel_mse":0.16459454453070066,"rel_mse_mc":0.015952041553711282},"f2_collapsed":0,"f2_fall":-0.04708560764789582,"f2_fall_stderr":0.000315129043830406,"f2_half_lives":-0.09954714455237847,"f2_rho":0.4377897624210847,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7076354622840881,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6605341094732284,"g_norm_tail":0.7076197171211243,"g_norm_tail_over_floor":500.3627004776534,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
