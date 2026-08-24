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
| 2026-08-23T06:46:44Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-c5bebfa2cb00-7 | NeuralSDE+MIC | double_well_2d | 7 | a8ba3b5* | ok | smoke | {"best_val_mse":0.013285944238305092,"brownian_stream":"train:<epoch>","brownian_val":"entropy=653485363,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01629447750747204,"oos_mse_mc":0.0012176837772130966,"rel_mse":0.2205342663025173,"rel_mse_mc":0.016480491553748047},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08568301796913147,"oos_mse_mc":0.007179753389209509,"rel_mse":0.5710021240593051,"rel_mse_mc":0.04784675653993482},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01703568361699581,"oos_mse_mc":0.001173707190901041,"rel_mse":0.24828900260520945,"rel_mse_mc":0.017106363652897565},"f2_collapsed":0,"f2_fall":-0.049107641180356265,"f2_fall_stderr":0.0016508743026557996,"f2_half_lives":-0.10632559266350662,"f2_rho":0.4108210416467824,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6926426887512207,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6434864940245947,"g_norm_tail":0.692594135204951,"g_norm_tail_over_floor":489.7380096134533,"lambda_cont":110.10572814941406,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
