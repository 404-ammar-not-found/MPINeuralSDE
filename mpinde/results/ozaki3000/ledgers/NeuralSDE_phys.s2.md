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
| 2026-08-23T03:53:19Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-cff4d2367976-2 | NeuralSDE+phys | double_well_2d | 2 | a8ba3b5* | ok | smoke | {"best_val_mse":0.034469593316316605,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1292204264,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03591373190283775,"oos_mse_mc":0.0007304500322788954,"rel_mse":0.4888714828218023,"rel_mse_mc":0.009943165413542265},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.16284924745559692,"oos_mse_mc":0.013058356009423733,"rel_mse":1.078839536086889,"rel_mse_mc":0.08650865849215372},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03529347851872444,"oos_mse_mc":0.0006790384650230408,"rel_mse":0.5159771270506704,"rel_mse_mc":0.009927282036969121},"f2_collapsed":0,"f2_fall":-0.00272074361642205,"f2_fall_stderr":0.00044703092507823624,"f2_half_lives":-0.005920934983954071,"f2_rho":0.1352414923601658,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6657289266586304,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6629911722739538,"g_norm_tail":0.6657119158903758,"g_norm_tail_over_floor":470.7294100427732,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
