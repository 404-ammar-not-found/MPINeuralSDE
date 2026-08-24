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
| 2026-08-23T05:42:27Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-680d1d47b7bd-3 | NeuralSDE+MIC | double_well_2d | 3 | a8ba3b5* | ok | smoke | {"best_val_mse":0.019994070753455162,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1635900346,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02005147747695446,"oos_mse_mc":0.0011322428472340107,"rel_mse":0.27377998922020197,"rel_mse_mc":0.015459482695429906},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.06773649156093597,"oos_mse_mc":0.005445415619760752,"rel_mse":0.44864183647587197,"rel_mse_mc":0.036066841725538076},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02256021648645401,"oos_mse_mc":0.0012697638012468815,"rel_mse":0.3296767290691302,"rel_mse_mc":0.018555300954680703},"f2_collapsed":0,"f2_fall":-0.0686932545900345,"f2_fall_stderr":0.0002758046213286069,"f2_half_lives":-0.15093639619064117,"f2_rho":0.5091812654645851,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6928447484970093,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6242569663127263,"g_norm_tail":0.6929502209027608,"g_norm_tail_over_floor":489.9898002250582,"lambda_cont":149.97483825683594,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
