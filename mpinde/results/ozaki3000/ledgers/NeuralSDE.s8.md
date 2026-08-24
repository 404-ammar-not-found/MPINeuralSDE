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
| 2026-08-23T08:28:17Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-6b0535eb05a5-8 | NeuralSDE | double_well_2d | 8 | a8ba3b5* | ok | smoke | {"best_val_mse":0.037068549543619156,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1598049678,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03696678951382637,"oos_mse_mc":0.0007690658094361424,"rel_mse":0.504326143534854,"rel_mse_mc":0.01049212120652225},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.20878276228904724,"oos_mse_mc":0.018818726763129234,"rel_mse":1.3834737344295718,"rel_mse_mc":0.12470001461481706},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03482584282755852,"oos_mse_mc":0.000741409370675683,"rel_mse":0.5090848539257422,"rel_mse_mc":0.010837938139301983},"f2_collapsed":0,"f2_fall":-0.002033331394195481,"f2_fall_stderr":0.000307485262392163,"f2_half_lives":-0.004443442236836153,"f2_rho":0.0285144476127164,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.662652850151062,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6605792901913325,"g_norm_tail":0.662612621585528,"g_norm_tail_over_floor":468.53787802292254,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
