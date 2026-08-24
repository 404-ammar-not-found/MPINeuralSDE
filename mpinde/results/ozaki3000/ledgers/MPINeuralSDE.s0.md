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
| 2026-08-23T01:09:54Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-66984e700a93-0 | MPINeuralSDE | double_well_2d | 0 | a8ba3b5* | ok | smoke | {"best_val_mse":0.022066425532102585,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1526144183,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.020571229979395866,"oos_mse_mc":0.0012252157321199775,"rel_mse":0.27792935152926174,"rel_mse_mc":0.01655338048559533},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08273206651210785,"oos_mse_mc":0.006113913841545582,"rel_mse":0.5487650270297308,"rel_mse_mc":0.040553830994528174},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.021699698641896248,"oos_mse_mc":0.001202568644657731,"rel_mse":0.31794600989572547,"rel_mse_mc":0.017620148501762953},"f2_collapsed":0,"f2_fall":-0.04027727663516989,"f2_fall_stderr":0.001901690950211133,"f2_half_lives":-0.08643218656838464,"f2_rho":0.39872772252530253,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6940944790840149,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6537704958518347,"g_norm_tail":0.6940477724870046,"g_norm_tail_over_floor":490.765886392979,"lambda_cont":98.92961883544922,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
