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
| 2026-08-23T02:31:00Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-106ac9900fe9-5 | MPINeuralSDE | double_well_2d | 5 | a8ba3b5* | ok | smoke | {"best_val_mse":0.026693325489759445,"brownian_stream":"train:<epoch>","brownian_val":"entropy=744551336,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01959255151450634,"oos_mse_mc":0.0012029821518808603,"rel_mse":0.26684284390163765,"rel_mse_mc":0.016384143072026538},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.07302243262529373,"oos_mse_mc":0.0058229840360581875,"rel_mse":0.4836856956972042,"rel_mse_mc":0.038570258967229765},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.021893136203289032,"oos_mse_mc":0.001223818282596767,"rel_mse":0.3192921682590774,"rel_mse_mc":0.01784831381848848},"f2_collapsed":0,"f2_fall":-0.07104404290517174,"f2_fall_stderr":0.00015497204701962495,"f2_half_lives":-0.15607882128767564,"f2_rho":0.6582347184705243,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6942616701126099,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6232192770640055,"g_norm_tail":0.6942633199691772,"g_norm_tail_over_floor":490.91830147929096,"lambda_cont":153.1074981689453,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
