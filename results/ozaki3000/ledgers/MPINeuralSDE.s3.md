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
| 2026-08-23T01:09:54Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-759572cca6d2-3 | MPINeuralSDE | double_well_2d | 3 | a8ba3b5* | ok | smoke | {"best_val_mse":0.019627759233117104,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1635900346,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.019427509978413582,"oos_mse_mc":0.001133338431827724,"rel_mse":0.265260430824128,"rel_mse_mc":0.015474442069487263},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.06744705885648727,"oos_mse_mc":0.0054654148407280445,"rel_mse":0.4467248205692158,"rel_mse_mc":0.0361993038034146},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.022056983783841133,"oos_mse_mc":0.0012728756992146373,"rel_mse":0.3223229254605637,"rel_mse_mc":0.018600776432967512},"f2_collapsed":0,"f2_fall":-0.0688087127606074,"f2_fall_stderr":0.00027169577696487766,"f2_half_lives":-0.15118009318094372,"f2_rho":0.47423194513688277,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6929482817649841,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6242446154356003,"g_norm_tail":0.6930533281962077,"g_norm_tail_over_floor":490.0627080914443,"lambda_cont":149.6865692138672,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
