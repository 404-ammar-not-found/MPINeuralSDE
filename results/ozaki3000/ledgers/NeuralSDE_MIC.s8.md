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
| 2026-08-23T06:46:50Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-403e0c79a3fa-8 | NeuralSDE+MIC | double_well_2d | 8 | a8ba3b5* | ok | smoke | {"best_val_mse":0.017986908555030823,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1598049678,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02100873552262783,"oos_mse_mc":0.0012644107919186354,"rel_mse":0.2866154719158658,"rel_mse_mc":0.017249954824318195},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03873598203063011,"oos_mse_mc":0.0026053667534142733,"rel_mse":0.25667927747781505,"rel_mse_mc":0.017264146667856802},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.022858761250972748,"oos_mse_mc":0.001333010965026915,"rel_mse":0.334149860063917,"rel_mse_mc":0.01948598404779573},"f2_collapsed":0,"f2_fall":-0.05938891152540837,"f2_fall_stderr":0.00013873165528646128,"f2_half_lives":-0.1313733537036256,"f2_rho":0.8710305270033919,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6838521361351013,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6243580845991771,"g_norm_tail":0.6837469961245854,"g_norm_tail_over_floor":483.4821375756263,"lambda_cont":766.6025390625,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
