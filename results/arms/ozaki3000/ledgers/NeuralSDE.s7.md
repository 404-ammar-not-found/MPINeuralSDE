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
| 2026-08-23T08:28:13Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE.ozaki-0aea3b2b4be8-7 | NeuralSDE | double_well_2d | 7 | a8ba3b5* | ok | smoke | {"best_val_mse":0.005329637788236141,"brownian_stream":"train:<epoch>","brownian_val":"entropy=653485363,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.00743952626362443,"oos_mse_mc":0.0008736494346521795,"rel_mse":0.10068874641122723,"rel_mse_mc":0.011824229761809761},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.04821319133043289,"oos_mse_mc":0.0045944564044475555,"rel_mse":0.321298598226349,"rel_mse_mc":0.03061801886991589},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.008882828988134861,"oos_mse_mc":0.0009654471068643034,"rel_mse":0.12946406771637461,"rel_mse_mc":0.014071048660932051},"f2_collapsed":0,"f2_fall":-0.04635327696800229,"f2_fall_stderr":0.0002708682671605096,"f2_half_lives":-0.0980071605520291,"f2_rho":0.5616435446270606,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.707268238067627,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6608342204491298,"g_norm_tail":0.707187497417132,"g_norm_tail_over_floor":500.05707499399807,"lambda_data":1.0,"lambda_reg":1e-05,"method":"NeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
