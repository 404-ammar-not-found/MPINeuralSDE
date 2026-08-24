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
| 2026-08-23T07:50:41Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-b426b4498863-1 | NeuralSDE | double_well_2d | 1 | a8ba3b5* | ok | smoke | {"best_val_mse":0.004920259118080139,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1260613859,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.011580835096538067,"oos_mse_mc":0.0010434016585350037,"rel_mse":0.15819878957093655,"rel_mse_mc":0.014253279363867914},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03622758388519287,"oos_mse_mc":0.00313234468922019,"rel_mse":0.24006517614816403,"rel_mse_mc":0.02075675046300976},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.014707687310874462,"oos_mse_mc":0.0012673824094235897,"rel_mse":0.21420671068456917,"rel_mse_mc":0.0184584992317525},"f2_collapsed":0,"f2_fall":-0.04341890633106238,"f2_fall_stderr":0.0009169687957402313,"f2_half_lives":-0.09152137850006838,"f2_rho":0.4221603491289277,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7078354358673096,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6643671602010727,"g_norm_tail":0.707786066532135,"g_norm_tail_over_floor":500.48032727422554,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
