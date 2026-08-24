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
| 2026-08-23T08:28:01Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-023f4505534d-6 | NeuralSDE | double_well_2d | 6 | a8ba3b5* | ok | smoke | {"best_val_mse":0.022806858643889427,"brownian_stream":"train:<epoch>","brownian_val":"entropy=419399636,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.020944006741046906,"oos_mse_mc":0.001333809457719326,"rel_mse":0.28627404809958534,"rel_mse_mc":0.01823123082170565},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03446049243211746,"oos_mse_mc":0.002296394668519497,"rel_mse":0.22742906552684872,"rel_mse_mc":0.015155526105442702},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.018830468878149986,"oos_mse_mc":0.0012765730498358607,"rel_mse":0.27511145648895763,"rel_mse_mc":0.018650619478906727},"f2_collapsed":0,"f2_fall":-0.04482648193836214,"f2_fall_stderr":0.0003413057858997475,"f2_half_lives":-0.09492056437711233,"f2_rho":0.7407577960841996,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7054179906845093,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6605631937583287,"g_norm_tail":0.7053896756966909,"g_norm_tail_over_floor":498.78582306410965,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
