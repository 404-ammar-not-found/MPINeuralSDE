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
| 2026-08-23T01:09:54Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-2a546a7faa7f-4 | MPINeuralSDE | double_well_2d | 4 | a8ba3b5* | ok | smoke | {"best_val_mse":0.016978727653622627,"brownian_stream":"train:<epoch>","brownian_val":"entropy=792043338,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.022010818123817444,"oos_mse_mc":0.0011417224304750562,"rel_mse":0.2989462505332388,"rel_mse_mc":0.015506630331813405},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.06471509486436844,"oos_mse_mc":0.004953755997121334,"rel_mse":0.42878070793449297,"rel_mse_mc":0.03282193837971574},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.025244874879717827,"oos_mse_mc":0.001368081895634532,"rel_mse":0.3713114770653192,"rel_mse_mc":0.020122285304752956},"f2_collapsed":0,"f2_fall":-0.050192091067632005,"f2_fall_stderr":0.0016097818598271383,"f2_half_lives":-0.10870210677684021,"f2_rho":0.45291044987893886,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6931459307670593,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6427830348412196,"g_norm_tail":0.6929751259088516,"g_norm_tail_over_floor":490.00741072375047,"lambda_cont":98.51868438720703,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
