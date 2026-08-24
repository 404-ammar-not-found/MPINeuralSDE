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
| 2026-08-23T07:50:53Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-c9e55be831d3-3 | NeuralSDE | double_well_2d | 3 | a8ba3b5* | ok | smoke | {"best_val_mse":0.017467306926846504,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1635900346,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02512500248849392,"oos_mse_mc":0.0015176458982750773,"rel_mse":0.3430532015214946,"rel_mse_mc":0.02072171981363421},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.038733940571546555,"oos_mse_mc":0.0021886585745960474,"rel_mse":0.2565480654775456,"rel_mse_mc":0.014496230920414344},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.0281271543353796,"oos_mse_mc":0.0014659410808235407,"rel_mse":0.41102745594859397,"rel_mse_mc":0.021422076904068606},"f2_collapsed":0,"f2_fall":-0.04441161175568897,"f2_fall_stderr":0.00043096477985007096,"f2_half_lives":-0.09403287614428958,"f2_rho":0.7433691288187921,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7051746845245361,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6608327080806097,"g_norm_tail":0.7052443198362986,"g_norm_tail_over_floor":498.6830409495411,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
