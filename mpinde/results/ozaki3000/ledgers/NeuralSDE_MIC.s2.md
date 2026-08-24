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
| 2026-08-23T05:42:27Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-cd0dc3781c68-2 | NeuralSDE+MIC | double_well_2d | 2 | a8ba3b5* | ok | smoke | {"best_val_mse":0.015991583466529846,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1292204264,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01993371546268463,"oos_mse_mc":0.001223245169967413,"rel_mse":0.27134535764344037,"rel_mse_mc":0.016651283577711565},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.07496356964111328,"oos_mse_mc":0.005733775440603495,"rel_mse":0.49661671454668976,"rel_mse_mc":0.037984966358630044},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.019440248608589172,"oos_mse_mc":0.0011716251028701663,"rel_mse":0.2842089794624674,"rel_mse_mc":0.017128710644084975},"f2_collapsed":0,"f2_fall":-0.07070022483666738,"f2_fall_stderr":5.785812923976772e-05,"f2_half_lives":-0.15535043039129298,"f2_rho":0.5425798633977627,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6939245462417603,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.623271178205808,"g_norm_tail":0.6939714030424754,"g_norm_tail_over_floor":490.71188504087695,"lambda_cont":104.80316162109375,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
