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
| 2026-08-23T07:50:49Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-9530563afea5-2 | NeuralSDE | double_well_2d | 2 | a8ba3b5* | ok | smoke | {"best_val_mse":0.03329772129654884,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1292204264,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.034640826284885406,"oos_mse_mc":0.000674195762258023,"rel_mse":0.4715441821220641,"rel_mse_mc":0.009177411125653298},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.17972461879253387,"oos_mse_mc":0.015220025554299355,"rel_mse":1.1906351605430245,"rel_mse_mc":0.10082923968999591},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03445388749241829,"oos_mse_mc":0.000650400179438293,"rel_mse":0.503702638981243,"rel_mse_mc":0.009508601638218336},"f2_collapsed":0,"f2_fall":-0.002602793176968876,"f2_fall_stderr":0.00039985006140243196,"f2_half_lives":-0.005687304499321299,"f2_rho":0.10815125735013971,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6629838347434998,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.660362619360288,"g_norm_tail":0.6629654125372568,"g_norm_tail_over_floor":468.7873388972312,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
