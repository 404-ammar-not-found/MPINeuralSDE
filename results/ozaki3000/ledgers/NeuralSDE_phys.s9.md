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
| 2026-08-23T04:47:59Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-d05ac2ee62f7-9 | NeuralSDE+phys | double_well_2d | 9 | a8ba3b5* | ok | smoke | {"best_val_mse":0.009678727015852928,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1697487233,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.020683089271187782,"oos_mse_mc":0.0013263928703963757,"rel_mse":0.28185758493176155,"rel_mse_mc":0.018075341824468766},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03459598124027252,"oos_mse_mc":0.002277038060128689,"rel_mse":0.23046851318031258,"rel_mse_mc":0.015168976701525264},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.019403167068958282,"oos_mse_mc":0.0012189083499833941,"rel_mse":0.2847158853546716,"rel_mse_mc":0.01788587351617565},"f2_collapsed":0,"f2_fall":-0.049894127249717646,"f2_fall_stderr":0.00026746335402339324,"f2_half_lives":-0.10487131587959501,"f2_rho":0.8783877384875265,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.713046133518219,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6631535212198894,"g_norm_tail":0.713047648469607,"g_norm_tail_over_floor":504.2008275419806,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
