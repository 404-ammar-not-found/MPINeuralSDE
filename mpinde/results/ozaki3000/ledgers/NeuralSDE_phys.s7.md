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
| 2026-08-23T04:47:58Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-6c780074007b-7 | NeuralSDE+phys | double_well_2d | 7 | a8ba3b5* | ok | smoke | {"best_val_mse":0.004773347172886133,"brownian_stream":"train:<epoch>","brownian_val":"entropy=653485363,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.009813830256462097,"oos_mse_mc":0.0009889111388474703,"rel_mse":0.13282328458687212,"rel_mse_mc":0.01338421675580174},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04156597703695297,"oos_mse_mc":0.0038502535317093134,"rel_mse":0.27700075063694385,"rel_mse_mc":0.025658560956573637},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.011091829277575016,"oos_mse_mc":0.0010035161394625902,"rel_mse":0.16165944914488742,"rel_mse_mc":0.014625890175177222},"f2_collapsed":0,"f2_fall":-0.047221773664156586,"f2_fall_stderr":0.0003293958039109294,"f2_half_lives":-0.09939436746845666,"f2_rho":0.7227217478579719,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7107565402984619,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.663491714000702,"g_norm_tail":0.7107134876648585,"g_norm_tail_over_floor":502.5503266085631,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
