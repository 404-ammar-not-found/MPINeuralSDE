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
| 2026-08-23T01:09:54Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-9232d7236666-1 | MPINeuralSDE | double_well_2d | 1 | a8ba3b5* | ok | smoke | {"best_val_mse":0.021959858015179634,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1260613859,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.023539384827017784,"oos_mse_mc":0.0012298523215577006,"rel_mse":0.3215572731908954,"rel_mse_mc":0.016800268485673238},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.08557039499282837,"oos_mse_mc":0.0068878247402608395,"rel_mse":0.5670395780907711,"rel_mse_mc":0.045642764834275804},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.024162322282791138,"oos_mse_mc":0.001340635702945292,"rel_mse":0.3519066078394341,"rel_mse_mc":0.01952538016432532},"f2_collapsed":0,"f2_fall":-0.04334077080090848,"f2_fall_stderr":0.0016865180206187568,"f2_half_lives":-0.09339936824975059,"f2_rho":0.4595992186221354,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6928157210350037,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.649441638191541,"g_norm_tail":0.6927824089924495,"g_norm_tail_over_floor":489.8711392853132,"lambda_cont":113.39691925048828,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
