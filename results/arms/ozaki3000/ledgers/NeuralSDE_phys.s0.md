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
| 2026-08-23T03:53:19Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-27508e0017d3-0 | NeuralSDE+phys | double_well_2d | 0 | a8ba3b5* | ok | smoke | {"best_val_mse":0.008878088556230068,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1526144183,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.012529957108199596,"oos_mse_mc":0.0009938781149685383,"rel_mse":0.16928703328449046,"rel_mse_mc":0.013427874410040985},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.05472848564386368,"oos_mse_mc":0.0044785295613110065,"rel_mse":0.3630161842047528,"rel_mse_mc":0.029706261336305807},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.012567768804728985,"oos_mse_mc":0.0010142212267965078,"rel_mse":0.18414410409119833,"rel_mse_mc":0.014860464275930043},"f2_collapsed":0,"f2_fall":-0.04773528933525084,"f2_fall_stderr":0.0004097593612761351,"f2_half_lives":-0.10045452414848122,"f2_rho":0.75646864982985,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.711097240447998,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6633821521202723,"g_norm_tail":0.7111174414555231,"g_norm_tail_over_floor":502.83596507322807,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
