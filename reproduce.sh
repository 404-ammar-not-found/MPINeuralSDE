#!/usr/bin/env bash
# One command recreates every paper artefact from the shipped results/ and builds the PDF:
#
#     bash reproduce.sh
#
# Nothing retrains: every table, macro file and figure is regenerated from results/
# (the commands below are the artefact-by-artefact record), each regenerated file is
# checked byte-for-byte against the committed version (modulo the "% generated" provenance
# stamp), and the paper is rebuilt with latexmk if available.  Runtime: about 4 minutes on
# a laptop CPU (fig_extrap_mech dominates); the environment bootstrap on a fresh clone adds
# the pip install.
set -euo pipefail
cd "$(dirname "$0")"

# --- environment: reuse .venv if it already has the package, else bootstrap it ----------
PY=.venv/bin/python
if ! $PY -c "import mpinde" >/dev/null 2>&1; then
    echo "== bootstrapping .venv (first run only)"
    python3 -m venv .venv
    $PY -m pip install --quiet torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
    $PY -m pip install --quiet -r requirements-lock.txt
    $PY -m pip install --quiet -e . --no-deps
fi

# --- regenerate every artefact into paper/ ---------------------------------------------
run() { echo "== $*"; $PY "$@"; }

run scripts/build_workshop_table.py \
    --arm 0.01=results/arms/lam0.01 --arm 0.1=results/arms/lam0.1 \
    --arm 1.0=results/arms/conv3000 --arm 10=results/arms/lam10 \
    --reuse results/arms/conv3000 --reuse results/arms/lam0.01 \
    --runs-root results --out paper/generated
run scripts/build_robustness_table.py --runs-root results --out paper/generated/robustness_table.tex
run scripts/build_mechanism_macros.py --runs-root results --out paper/generated/mechanism_macros.tex
run scripts/build_pairwise_table.py \
    --arm 0.01=results/arms/lam0.01 --arm 0.1=results/arms/lam0.1 \
    --arm 1.0=results/arms/conv3000 --arm 10=results/arms/lam10 \
    --reuse results/arms/conv3000 --reuse results/arms/lam0.01 \
    --out paper/generated/pairwise_table.tex --compact-out paper/generated/pairwise_compact.tex
run scripts/build_six_axis_table.py --in-dir results/derived/six_axis --lam 0.01 \
    --out paper/generated/six_axis_table.tex
run scripts/build_fixed_table.py --arm OzT=results/arms/ozaki3000 --prefix OzT \
    --label tab:ozaki --caption "Superseded by ozaki_table_short.tex" --out paper/generated/ozaki_table.tex
run scripts/build_extrap_shell_table.py --in results/derived/extrap_shells_box0.5.json \
    --lam 0.01 --metric mse_oos --prefix ShellAOos --label tab:shells-A-Oos \
    --variant Colloc=results/derived/extrap_shells_colloc.json --out paper/generated/shell_Oos_A.tex
run scripts/build_extrap_shell_table.py --in results/derived/extrap_shells_box0.5.json \
    --lam 0.01 --metric mse_step1 --prefix ShellAStep --label tab:shells-A-Step \
    --out paper/generated/shell_Step_A.tex
run scripts/build_decompose_macros.py --in results/derived/extrap_decompose_box0.5.json \
    --shell '(0.75,1]' --lam 0.01 --shells-json results/derived/extrap_shells_box0.5.json \
    --out paper/generated/decompose_macros.tex
run scripts/build_decompose_macros.py --in results/derived/extrap_decompose_box0.5.json \
    --shell '(1,1.5]' --lam 0.01 --prefix DecFar --out paper/generated/decompose_far_macros.tex
run scripts/build_ozaki_sigma_macros.py --in results/derived/ozaki_sigma_recovery.json \
    --out paper/generated/ozaki_sigma_macros.tex
run scripts/build_mfpt_signed_macros.py --in-dir results/derived/six_axis \
    --json-out "$(mktemp)" --out paper/generated/mfpt_signed_macros.tex
run scripts/build_run_inventory.py --runs-root results --out paper/generated/run_inventory.tex
run scripts/build_short_tables.py --paper paper/generated

run scripts/fig_drift_field.py \
    --base results/extrap/extrap.NeuralSDE.box0.5.L200-96b944cd08ee-0 \
    --phys results/extrap/extrap.NeuralSDE+phys.box0.5.L200-0c041418b0ad-0 \
    --mic results/extrap/extrap.NeuralSDE+MIC.box0.5.L200-e6f5002b61aa-0 \
    --mpinsde results/extrap/extrap.MPINeuralSDE.box0.5.L200-5572e01183e7-0 \
    --lim 1.5 --train-box 0.5 --out paper/figures/fig_drift_extrap.pdf
run scripts/fig_extrap_mech.py \
    --base results/extrap/extrap.NeuralSDE.box0.5.L200-96b944cd08ee-0 \
    --phys results/extrap/extrap.NeuralSDE+phys.box0.5.L200-0c041418b0ad-0 \
    --mic results/extrap/extrap.NeuralSDE+MIC.box0.5.L200-e6f5002b61aa-0 \
    --mpinsde results/extrap/extrap.MPINeuralSDE.box0.5.L200-5572e01183e7-0 \
    --out paper/figures/fig_extrap_mech.pdf

# --- verify: every regenerated file matches the committed one (modulo provenance) -------
echo
if ! git rev-parse HEAD >/dev/null 2>&1; then
    echo "not a git checkout -- skipping the committed-file comparison."
    fail=0
else
fail=0
for f in table1 table2 numbers robustness_table robustness_macros pairwise_table \
         pairwise_compact pairwise_table_macros six_axis_table six_axis_table_macros \
         ozaki_table ozaki_table_macros shell_Oos_A shell_Oos_A_macros shell_Step_A \
         shell_Step_A_macros decompose_macros decompose_far_macros ozaki_sigma_macros \
         mfpt_signed_macros run_inventory table1_short table1_full_appendix \
         ozaki_table_short; do
    if git show "HEAD:paper/generated/$f.tex" 2>/dev/null | grep -v "% generated" \
            | diff -q - <(grep -v "% generated" "paper/generated/$f.tex") >/dev/null; then
        echo "OK   paper/generated/$f.tex"
    else
        echo "DIFF paper/generated/$f.tex"; fail=1
    fi
done
if git show "HEAD:paper/figures/fig_extrap_mech.json" 2>/dev/null | cmp -s - "paper/figures/fig_extrap_mech.json"; then
    echo "OK   paper/figures/fig_extrap_mech.json (byte-identical)"
else
    echo "DIFF paper/figures/fig_extrap_mech.json"; fail=1
fi
# Figure PDFs are compared but not gated: the plotted paths come from floating-point
# simulation, so a different CPU/BLAS moves the vector paths at the last digit while the
# provenance JSON (checked above, gated) and every number stay identical (README, Determinism).
for f in fig_drift_extrap fig_extrap_mech fig_extrap_mech_b; do
    if git show "HEAD:paper/figures/$f.pdf" 2>/dev/null | cmp -s - "paper/figures/$f.pdf"; then
        echo "OK   paper/figures/$f.pdf (byte-identical)"
    else
        echo "WARN paper/figures/$f.pdf differs (float-level, platform-dependent; not a failure)"
    fi
done
[ "$fail" -eq 0 ] && echo "All artefacts reproduce the committed files." \
                  || echo "Some artefacts differ from the committed files (see DIFF lines)."
echo "(regeneration rewrites the '% generated' stamps; 'git checkout -- paper' restores them)"
fi

# --- the PDF ----------------------------------------------------------------------------
if command -v latexmk >/dev/null 2>&1; then
    echo "== building paper/main.pdf"
    (cd paper && SOURCE_DATE_EPOCH=0 latexmk -pdf -quiet main.tex >/dev/null)
    echo "wrote paper/main.pdf"
else
    echo "latexmk not found -- skipping the PDF build (tables and figures are regenerated)."
fi
exit "$fail"
