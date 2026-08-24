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
| 2026-08-23T08:28:25Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-8c6bc07b0823-9 | NeuralSDE | double_well_2d | 9 | a8ba3b5* | ok | smoke | {"best_val_mse":0.008491139858961105,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1697487233,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.016922734677791595,"oos_mse_mc":0.0013602074468508363,"rel_mse":0.2306135805623247,"rel_mse_mc":0.018536147378415573},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.029968800023198128,"oos_mse_mc":0.0022628107108175755,"rel_mse":0.19964355456340854,"rel_mse_mc":0.015074196272065044},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.015221635811030865,"oos_mse_mc":0.001222131890244782,"rel_mse":0.22335742210028306,"rel_mse_mc":0.017933175133159646},"f2_collapsed":0,"f2_fall":-0.047247370084126716,"f2_fall_stderr":0.0002167134789838345,"f2_half_lives":-0.09982587636823731,"f2_rho":0.9143719887079987,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.708131730556488,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6608873669306438,"g_norm_tail":0.7081347370147705,"g_norm_tail_over_floor":500.7268745368966,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
