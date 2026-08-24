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
| 2026-08-23T05:42:28Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-b06a77533a88-4 | NeuralSDE+MIC | double_well_2d | 4 | a8ba3b5* | ok | smoke | {"best_val_mse":0.018102038651704788,"brownian_stream":"train:<epoch>","brownian_val":"entropy=792043338,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02312268316745758,"oos_mse_mc":0.0011274117277935147,"rel_mse":0.31404736691668705,"rel_mse_mc":0.015312266157290191},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.05869637057185173,"oos_mse_mc":0.004245986696332693,"rel_mse":0.38890257487946656,"rel_mse_mc":0.028132493628980706},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.025846265256404877,"oos_mse_mc":0.0013239168329164386,"rel_mse":0.38015697216421057,"rel_mse_mc":0.01947268769630566},"f2_collapsed":0,"f2_fall":-0.05014863153298699,"f2_fall_stderr":0.0016361885857757883,"f2_half_lives":-0.10861803459303368,"f2_rho":0.46400399288933253,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6930645108222961,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.642742617726326,"g_norm_tail":0.692891249259313,"g_norm_tail_over_floor":489.94810097607854,"lambda_cont":100.22291564941406,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
