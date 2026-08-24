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
| 2026-08-23T04:47:58Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-46385b46e83e-6 | NeuralSDE+phys | double_well_2d | 6 | a8ba3b5* | ok | smoke | {"best_val_mse":0.03779188543558121,"brownian_stream":"train:<epoch>","brownian_val":"entropy=419399636,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03600949048995972,"oos_mse_mc":0.0006277392385527492,"rel_mse":0.49219720034549636,"rel_mse_mc":0.008580281087767056},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.16357970237731934,"oos_mse_mc":0.013460107147693634,"rel_mse":1.0795777304447256,"rel_mse_mc":0.08883272989121557},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.035351771861314774,"oos_mse_mc":0.0006347455200739205,"rel_mse":0.516486261660854,"rel_mse_mc":0.009273575618189641},"f2_collapsed":0,"f2_fall":-0.002097213864326486,"f2_fall_stderr":0.00042106235986427595,"f2_half_lives":-0.00456488327965905,"f2_rho":0.0039967208885245435,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6652556657791138,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6631739153464635,"g_norm_tail":0.66527112921079,"g_norm_tail_over_floor":470.4177267925814,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
