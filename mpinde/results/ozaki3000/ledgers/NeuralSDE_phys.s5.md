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
| 2026-08-23T04:47:57Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-7a9164b916c2-5 | NeuralSDE+phys | double_well_2d | 5 | a8ba3b5* | ok | smoke | {"best_val_mse":0.009023581631481647,"brownian_stream":"train:<epoch>","brownian_val":"entropy=744551336,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.008219693787395954,"oos_mse_mc":0.0009365648729726672,"rel_mse":0.11194899282539457,"rel_mse_mc":0.012755646903271986},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.0462530143558979,"oos_mse_mc":0.004096009768545628,"rel_mse":0.3063705182685226,"rel_mse_mc":0.02713113243398814},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.010311923921108246,"oos_mse_mc":0.0010805140482261777,"rel_mse":0.15039034307361968,"rel_mse_mc":0.015758348560284737},"f2_collapsed":0,"f2_fall":-0.048121573527654005,"f2_fall_stderr":0.00034178777086318895,"f2_half_lives":-0.10121904320816646,"f2_rho":0.5794119830457759,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7116407752037048,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6635210577646892,"g_norm_tail":0.7116426312923432,"g_norm_tail_over_floor":503.20733036825374,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
