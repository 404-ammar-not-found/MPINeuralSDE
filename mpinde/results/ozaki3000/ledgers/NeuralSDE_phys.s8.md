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
| 2026-08-23T04:47:58Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-0569f0d440cc-8 | NeuralSDE+phys | double_well_2d | 8 | a8ba3b5* | ok | smoke | {"best_val_mse":0.036571480333805084,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1598049678,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.0351785384118557,"oos_mse_mc":0.0006052916869521141,"rel_mse":0.4799296133569442,"rel_mse_mc":0.008257801948608114},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.14990383386611938,"oos_mse_mc":0.012130636721849442,"rel_mse":0.9933196211932227,"rel_mse_mc":0.0803821924382232},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.034906793385744095,"oos_mse_mc":0.0006579942419193685,"rel_mse":0.5102682420207808,"rel_mse_mc":0.009618574219042624},"f2_collapsed":0,"f2_fall":-0.002192260225613918,"f2_fall_stderr":0.00034229022686831144,"f2_half_lives":-0.004771965647627648,"f2_rho":0.0031196247910694214,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6653327941894531,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6630985963344574,"g_norm_tail":0.6652908565600714,"g_norm_tail_over_floor":470.4316761350331,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
