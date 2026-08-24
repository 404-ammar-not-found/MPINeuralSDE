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
| 2026-08-23T05:42:26Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-922334a225e3-0 | NeuralSDE+MIC | double_well_2d | 0 | a8ba3b5* | ok | smoke | {"best_val_mse":0.021983401849865913,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1526144183,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02050805278122425,"oos_mse_mc":0.0012143806088715792,"rel_mse":0.277075779963828,"rel_mse_mc":0.016406993140563795},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08256904780864716,"oos_mse_mc":0.006095099728554487,"rel_mse":0.5476837313908618,"rel_mse_mc":0.04042903496593019},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02179676480591297,"oos_mse_mc":0.0012050069635733962,"rel_mse":0.3193682678199063,"rel_mse_mc":0.01765587417974948},"f2_collapsed":0,"f2_fall":-0.040205052693684906,"f2_fall_stderr":0.0018995080391686703,"f2_half_lives":-0.0862768313561062,"f2_rho":0.4032734990303888,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6940606832504272,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6538087520996729,"g_norm_tail":0.6940138047933578,"g_norm_tail_over_floor":490.7418676064601,"lambda_cont":98.81804656982422,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
