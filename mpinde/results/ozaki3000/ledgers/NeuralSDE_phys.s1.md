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
| 2026-08-23T03:53:19Z | /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde/runs/extrap.NeuralSDE+phys.ozaki-4e6dc9dacc9b-1 | NeuralSDE+phys | double_well_2d | 1 | a8ba3b5* | ok | smoke | {"best_val_mse":0.005356605164706707,"brownian_stream":"train:<epoch>","brownian_val":"entropy=1260613859,antithetic=False","extrap_boundary":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.012289644218981266,"oos_mse_mc":0.0010992033639922738,"rel_mse":0.16788141607806514,"rel_mse_mc":0.01501555469077185},"extrap_exterior":{"n_paths":256,"n_samples":256,"nonfinite_frac":0.0,"oos_mse":0.03926491737365723,"oos_mse_mc":0.0033994470722973347,"rel_mse":0.26019234584236983,"rel_mse_mc":0.022526726633958476},"extrap_interior":{"n_paths":384,"n_samples":384,"nonfinite_frac":0.0,"oos_mse":0.014141696505248547,"oos_mse_mc":0.0012189324479550123,"rel_mse":0.2059634816699448,"rel_mse_mc":0.017752861818115678},"f2_collapsed":0,"f2_fall":-0.048589102824528996,"f2_fall_stderr":0.0004084652848062145,"f2_half_lives":-0.10223740537433688,"f2_rho":0.7313446821494092,"f2_rho_stderr":0.018260462247539938,"g_norm_final":0.7116361856460571,"g_norm_floor":0.0014142135623730952,"g_norm_head":0.6630583467086156,"g_norm_tail":0.7116474495331446,"g_norm_tail_over_floor":503.21073737899786,"lambda_data":1.0,"lambda_phys":0.01,"lambda_reg":1e-05,"method":"NeuralSDE+phys","n_nonfinite_skipped":0,"n_params":38148} |
