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
| 2026-08-23T07:50:36Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-28543db776a1-0 | NeuralSDE | double_well_2d | 0 | a8ba3b5* | ok | smoke | {"best_val_mse":0.005350652150809765,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1526144183,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.009425824508070946,"oos_mse_mc":0.001012548804283142,"rel_mse":0.12734839582966137,"rel_mse_mc":0.013680125768085454},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04079626500606537,"oos_mse_mc":0.0038988268934190273,"rel_mse":0.27060323545993015,"rel_mse_mc":0.025861072403231662},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.008397410623729229,"oos_mse_mc":0.0008960551349446177,"rel_mse":0.12303962672194757,"rel_mse_mc":0.013129083323884069},"f2_collapsed":0,"f2_fall":-0.04404935598373416,"f2_fall_stderr":0.0008606609170158975,"f2_half_lives":-0.09288384257695331,"f2_rho":0.3009271969919108,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7078333497047424,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6638114506006241,"g_norm_tail":0.7078608065843582,"g_norm_tail_over_floor":500.5331764719788,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
