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
| 2026-08-23T02:31:01Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-cfa2b21b6dc2-7 | MPINeuralSDE | double_well_2d | 7 | a8ba3b5* | ok | smoke | {"best_val_mse":0.013220659457147121,"brownian_stream":"train:<epoch>","brownian_val":"entropy=653485363,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01753723807632923,"oos_mse_mc":0.0011874011252075434,"rel_mse":0.23735416095587425,"rel_mse_mc":0.016070638098601705},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08552227169275284,"oos_mse_mc":0.006854703184217215,"rel_mse":0.5699308724797447,"rel_mse_mc":0.04568058013997061},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.017970070242881775,"oos_mse_mc":0.0011333526344969869,"rel_mse":0.2619073877867777,"rel_mse_mc":0.016518211295388597},"f2_collapsed":0,"f2_fall":-0.04929050385951994,"f2_fall_stderr":0.0016430266378732498,"f2_half_lives":-0.10671669549534442,"f2_rho":0.39824504380500486,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6927639245986938,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6434274129072826,"g_norm_tail":0.6927179167668025,"g_norm_tail_over_floor":489.8255363952244,"lambda_cont":109.23397827148438,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
