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
| 2026-08-23T02:31:00Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-305a4f8d56bd-6 | MPINeuralSDE | double_well_2d | 6 | a8ba3b5* | ok | smoke | {"best_val_mse":0.03185412287712097,"brownian_stream":"train:<epoch>","brownian_val":"entropy=419399636,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.025585070252418518,"oos_mse_mc":0.001502312603406608,"rel_mse":0.34971058908073854,"rel_mse_mc":0.02053442466889376},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04327385127544403,"oos_mse_mc":0.0026859615463763475,"rel_mse":0.28559463945930474,"rel_mse_mc":0.017726552194032595},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02538665570318699,"oos_mse_mc":0.0014736821176484227,"rel_mse":0.3708967813484681,"rel_mse_mc":0.021530364192281052},"f2_collapsed":0,"f2_fall":-0.0488992911577224,"f2_fall_stderr":7.319270202170649e-05,"f2_half_lives":-0.10904725737406962,"f2_rho":0.8511700443522271,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6732981204986572,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6242100902398428,"g_norm_tail":0.6731093813975652,"g_norm_tail_over_floor":475.9602080665004,"lambda_cont":451.9412841796875,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
