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
| 2026-08-23T06:46:52Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-e47191df34ca-9 | NeuralSDE+MIC | double_well_2d | 9 | a8ba3b5* | ok | smoke | {"best_val_mse":0.014162421226501465,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1697487233,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.021115422248840332,"oos_mse_mc":0.001349646714515984,"rel_mse":0.28774916808955214,"rel_mse_mc":0.018392232216070344},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03990374505519867,"oos_mse_mc":0.0026436608750373125,"rel_mse":0.26582733176110196,"rel_mse_mc":0.017611311497762773},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02252323180437088,"oos_mse_mc":0.0013677842216566205,"rel_mse":0.3304987017788032,"rel_mse_mc":0.020070430242698924},"f2_collapsed":0,"f2_fall":-0.0704046529531479,"f2_fall_stderr":0.00033612433797773573,"f2_half_lives":-0.154478777454276,"f2_rho":0.9219540206615578,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6948819160461426,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6243571291367213,"g_norm_tail":0.6947617820898692,"g_norm_tail_over_floor":491.27076742499685,"lambda_cont":646.30517578125,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
