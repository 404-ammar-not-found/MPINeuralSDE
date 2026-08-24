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
| 2026-08-23T02:31:01Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-df8e7cb4c500-9 | MPINeuralSDE | double_well_2d | 9 | a8ba3b5* | ok | smoke | {"best_val_mse":0.015161372721195221,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1697487233,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.024461062625050545,"oos_mse_mc":0.0013370999367907643,"rel_mse":0.3333416932752395,"rel_mse_mc":0.018221251269256427},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.038521867245435715,"oos_mse_mc":0.0023720136377960443,"rel_mse":0.2566216414379596,"rel_mse_mc":0.015801676625244024},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02428176812827587,"oos_mse_mc":0.0012956142891198397,"rel_mse":0.3563029316549849,"rel_mse_mc":0.019011430117425385},"f2_collapsed":0,"f2_fall":-0.07086021304130552,"f2_fall_stderr":0.00033627656975648244,"f2_half_lives":-0.15542564883209317,"f2_rho":0.928708840967649,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6953514218330383,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6243602236111959,"g_norm_tail":0.6952204366525014,"g_norm_tail_over_floor":491.5950851764563,"lambda_cont":645.630126953125,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
