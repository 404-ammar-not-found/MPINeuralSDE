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
| 2026-08-23T05:42:27Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-ac53efef5382-1 | NeuralSDE+MIC | double_well_2d | 1 | a8ba3b5* | ok | smoke | {"best_val_mse":0.02215168997645378,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1260613859,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.022970573976635933,"oos_mse_mc":0.00128266797401011,"rel_mse":0.3137871169310529,"rel_mse_mc":0.017521752560727837},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.049407102167606354,"oos_mse_mc":0.003463630797341466,"rel_mse":0.3274004058512219,"rel_mse_mc":0.022952046493589066},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.023686865344643593,"oos_mse_mc":0.0012941001914441586,"rel_mse":0.3449818794809592,"rel_mse_mc":0.01884762607874751},"f2_collapsed":0,"f2_fall":-0.04286482751369469,"f2_fall_stderr":0.0017067998793804055,"f2_half_lives":-0.09234942686233721,"f2_rho":0.4625651393961266,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6927495002746582,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6498504805564881,"g_norm_tail":0.6927153080701828,"g_norm_tail_over_floor":489.8236917681545,"lambda_cont":113.33039093017578,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
