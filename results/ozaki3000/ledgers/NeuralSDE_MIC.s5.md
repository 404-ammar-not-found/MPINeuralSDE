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
| 2026-08-23T06:46:36Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-cefbd0199107-5 | NeuralSDE+MIC | double_well_2d | 5 | a8ba3b5* | ok | smoke | {"best_val_mse":0.02571510523557663,"brownian_stream":"train:<epoch>","brownian_val":"entropy=744551336,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02171599306166172,"oos_mse_mc":0.0012793634086847305,"rel_mse":0.2957632997228454,"rel_mse_mc":0.01742442689856401},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08376970887184143,"oos_mse_mc":0.006696040742099285,"rel_mse":0.5548734648909885,"rel_mse_mc":0.0443532047493044},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.022198224440217018,"oos_mse_mc":0.0012288563884794712,"rel_mse":0.3237416278182839,"rel_mse_mc":0.01792179254644212},"f2_collapsed":0,"f2_fall":-0.07095113714536028,"f2_fall_stderr":0.00015486594505805592,"f2_half_lives":-0.15588611021368548,"f2_rho":0.6634955390550599,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6941661834716797,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6232160945733388,"g_norm_tail":0.6941672317186991,"g_norm_tail_over_floor":490.8503568257855,"lambda_cont":152.7793426513672,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
