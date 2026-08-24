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
| 2026-08-23T03:53:20Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-c22f7613887e-4 | NeuralSDE+phys | double_well_2d | 4 | a8ba3b5* | ok | smoke | {"best_val_mse":0.007337087299674749,"brownian_stream":"train:<epoch>","brownian_val":"entropy=792043338,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.01240873709321022,"oos_mse_mc":0.0010043770307675004,"rel_mse":0.16853281497727343,"rel_mse_mc":0.013641234487209102},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04334673285484314,"oos_mse_mc":0.003586627310141921,"rel_mse":0.28720100617283606,"rel_mse_mc":0.023763796798856016},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.014371667057275772,"oos_mse_mc":0.0011876848293468356,"rel_mse":0.21138407081768187,"rel_mse_mc":0.017468933371711796},"f2_collapsed":0,"f2_fall":-0.04753634015719099,"f2_fall_stderr":0.00037209636161725625,"f2_half_lives":-0.10006495734161362,"f2_rho":0.6819250699916745,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7108157277107239,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6632800114154815,"g_norm_tail":0.7108163515726725,"g_norm_tail_over_floor":502.6230623753177,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
