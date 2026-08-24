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
| 2026-08-23T02:31:01Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-274fbe4509eb-8 | MPINeuralSDE | double_well_2d | 8 | a8ba3b5* | ok | smoke | {"best_val_mse":0.016902558505535126,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1598049678,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.020479446277022362,"oos_mse_mc":0.001252977061085403,"rel_mse":0.27939457134198165,"rel_mse_mc":0.01709396871806298},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.0399366170167923,"oos_mse_mc":0.0025928306858986616,"rel_mse":0.2646351644725655,"rel_mse_mc":0.017181078757434392},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02234181948006153,"oos_mse_mc":0.0013156936038285494,"rel_mse":0.32659319165395573,"rel_mse_mc":0.019232838505269745},"f2_collapsed":0,"f2_fall":-0.06005018512407945,"f2_fall_stderr":0.00013849717802832544,"f2_half_lives":-0.13276980796375282,"f2_rho":0.8683984591553844,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6845123171806335,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6243631778160731,"g_norm_tail":0.6844133629401525,"g_norm_tail_over_floor":483.9533300696715,"lambda_cont":766.04833984375,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
