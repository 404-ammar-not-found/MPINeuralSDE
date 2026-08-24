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
| 2026-08-23T06:46:43Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+MIC.ozaki.lna_boundary.K50-355c524155d9-6 | NeuralSDE+MIC | double_well_2d | 6 | a8ba3b5* | ok | smoke | {"best_val_mse":0.03206672891974449,"brownian_stream":"train:<epoch>","brownian_val":"entropy=419399636,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02688232623040676,"oos_mse_mc":0.0015559194143861532,"rel_mse":0.3674421562633749,"rel_mse_mc":0.021267148807982004},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04398433119058609,"oos_mse_mc":0.0026679157745093107,"rel_mse":0.2902836074681545,"rel_mse_mc":0.017607457479476077},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02546287141740322,"oos_mse_mc":0.001455688034184277,"rel_mse":0.37201026344943483,"rel_mse_mc":0.02126747254582873},"f2_collapsed":0,"f2_fall":-0.050679293672243775,"f2_fall_stderr":7.345517781554913e-05,"f2_half_lives":-0.11286669219536205,"f2_rho":0.8623123655902628,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6750588417053223,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6242024743556976,"g_norm_tail":0.6748817680279414,"g_norm_tail_over_floor":477.2134746717238,"lambda_cont":455.5828857421875,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE+MIC","n_nonfinite_skipped":0,"n_params":38148} |
