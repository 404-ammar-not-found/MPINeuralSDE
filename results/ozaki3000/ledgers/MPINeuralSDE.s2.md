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
| 2026-08-23T01:09:54Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.MPINeuralSDE.ozaki.lna_boundary.K50-f5cb53059ce9-2 | MPINeuralSDE | double_well_2d | 2 | a8ba3b5* | ok | smoke | {"best_val_mse":0.016482798382639885,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1292204264,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.02068130113184452,"oos_mse_mc":0.0012155156582593918,"rel_mse":0.2815218126003553,"rel_mse_mc":0.016546066113890104},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.0752255991101265,"oos_mse_mc":0.005702417343854904,"rel_mse":0.498352619666548,"rel_mse_mc":0.037777229609174276},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.020604126155376434,"oos_mse_mc":0.0011738133616745472,"rel_mse":0.30122441647108644,"rel_mse_mc":0.0171607031622069},"f2_collapsed":0,"f2_fall":-0.07075634658336638,"f2_fall_stderr":5.776281339010827e-05,"f2_half_lives":-0.15546544741474463,"f2_rho":0.5353027381447487,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.6939879655838013,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6232791435718537,"g_norm_tail":0.69403549015522,"g_norm_tail_over_floor":490.75720147288536,"lambda_cont":104.67288208007812,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"MPINeuralSDE","n_nonfinite_skipped":0,"n_params":38148} |
