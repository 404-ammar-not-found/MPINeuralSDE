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
| 2026-08-23T03:53:20Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-c4baa578a625-3 | NeuralSDE+phys | double_well_2d | 3 | a8ba3b5* | ok | smoke | {"best_val_mse":0.03536447137594223,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1635900346,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.035971660166978836,"oos_mse_mc":0.0006714313058182597,"rel_mse":0.4911519520683214,"rel_mse_mc":0.00916762748849783},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.16021984815597534,"oos_mse_mc":0.013374457135796547,"rel_mse":1.061190543056,"rel_mse_mc":0.08858357963411387},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.03581823408603668,"oos_mse_mc":0.0007036523311398923,"rel_mse":0.5234187237219885,"rel_mse_mc":0.01028260657358256},"f2_collapsed":0,"f2_fall":-0.0028233756621678374,"f2_fall_stderr":0.0005524860671083823,"f2_half_lives":-0.006146750339239833,"f2_rho":-0.004066686229631803,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6654712557792664,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6626740193367004,"g_norm_tail":0.6654973949988683,"g_norm_tail_over_floor":470.57772086568207,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
