"""Derive the short-paper tables from the generated ones (paper/ is the cwd or pass --paper).

  table1.tex       -> table1_short.tex          (lambda = 0.01 and 10 rows; Holm/closure columns dropped)
                   -> table1_full_appendix.tex  (same table, label tab:sweep-full, for the appendix)
  shell_Oos_A.tex  -> shell_Oos_A_short.tex     (shorter caption)
  ozaki_table.tex  -> ozaki_table_short.tex     (caption without the fixed-dataset cross-reference)

Run after scripts/build_workshop_table.py / build_extrap_shell_table.py; never edit the outputs by hand.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

CAP1 = (r"\caption{Held-out MSE (mean over seeds, $\times 10^{-2}$) by stratum at the two $n=10$ arms, "
        r"$\lambda_{\mathrm{phys}} = 0.01$ and $10$ (full sweep: Table~\ref{tab:sweep-full}, "
        r"Appendix~\ref{app:sweepfull}); \textbf{bold}: best in the row. Right: \mpinsde{} vs \base{} "
        r"paired by seed, relative reduction, seeds in favour, verdict (win: gap clears the floor "
        r"$d_z > 1$) with paired-$t$ $p$. Non-physics cells are $\lambda$-independent.}" "\n  ")
CAP2 = (r"\caption{The extrapolation arm. Models are trained on initial conditions inside "
        r"$[-0.5,0.5]^2$ and then started from held-out initial conditions at increasing sup-norm distance "
        r"from the origin (one row per shell). Each entry is the held-out MSE ($\times 10^{-2}$, mean over "
        r"seeds) counted only on samples whose true state lies outside the training box; bold is the best "
        r"cell in the row. The last two columns compare \mpinsde{} with the plain neural SDE and with "
        r"\mic{} alone, paired by seed: relative reduction in error and the number of seeds on which "
        r"\mpinsde{} is better; $\dagger$ marks a gap that clears the decision floor. "
        r"$\lVert f\rVert/L$ is the true drift's size on the shell relative to the clamp, so a value "
        r"below $1$ means the drift there is representable; ``out'' is the share of (time $\times$ path) "
        r"samples that are actually outside the training box. Physics cells at "
        r"$\lambda_{\mathrm{phys}} = 0.01$.}" "\n  ")

CAP3 = (r"\caption{The consistent-likelihood arm: the Ozaki local-linearisation transition density "
        r"as the data term for every cell, the MIC cells with the segment-boundary LNA at $K=50$ (segment "
        r"length $0.2$), physics cells at $\lambda_{\mathrm{phys}}=0.01$; $n = \OzTOzTNSeeds$ seeds, $3000$ "
        r"epochs, otherwise as Table~\ref{tab:sweep}. Held-out MSE ($\times 10^{-2}$) per stratum (bold: best) "
        r"with each treated cell's relative reduction against \base{} and seeds in favour, paired by seed, and "
        r"the \mpinsde{}-vs-\mic{} contrast; $\dagger$ = the paired gap clears the floor.}" "\n  ")

def drop_last_col(src: str, spec_old: str, spec_new: str) -> str:
    """Remove the last tabular column (every row ending in \\\\) and shrink the column spec."""
    out = []
    for line in src.split("\n"):
        st = line.rstrip()
        if st.endswith(r"\\") and "&" in st and not st.lstrip().startswith("%"):
            cells = st[:-2].split("&")
            line = "&".join(cells[:-1]).rstrip() + r" \\"
        out.append(line)
    return "\n".join(out).replace(r"\begin{tabular}{" + spec_old + "}", r"\begin{tabular}{" + spec_new + "}")

CAP_FULL = (r"\caption{The full physics-weight sweep: held-out MSE (mean over seeds, $\times 10^{-2}$) by stratum "
            r"and $\lambda_{\mathrm{phys}}$; \textbf{bold}: best in the row. Right: \mpinsde{} vs \base{} paired by "
            r"seed, relative reduction, seeds in favour, verdict (win: gap clears the floor $d_z > 1$) with the paired-$t$ "
            r"$p$, and the Holm-adjusted sign-flip $p$ over the 27-hypothesis family. Non-physics cells are "
            r"$\lambda$-independent. Seed counts: $\lambda = 1$ (\base{} 10, \phys{} 5, \mic{} 10, \mpinsde{} 5) and "
            r"$\lambda = 10$ (\base{} 10, \phys{} 5, \mic{} 10, \mpinsde{} 10) are unequal; paired tests use the seed "
            r"intersection.}" "\n  ")

def recaption(src: str, cap: str, label: str) -> str:
    a = src.index(r"\caption{"); b = src.index(label)
    return src[:a] + cap + src[b:]

def short_table1(src: str) -> str:
    t = (src.replace(r"\begin{tabular}{llrrrrrclrl}", r"\begin{tabular}{llrrrrrcl}")
            .replace(r"& & & & & & \multicolumn{4}{c}{\mpinsde{} vs \base} & \\",
                     r"& & & & & & \multicolumn{3}{c}{\mpinsde{} vs \base} \\")
            .replace(r"\cmidrule(lr){7-10}", r"\cmidrule(lr){7-9}"))
    out = []
    for line in t.split("\n"):
        st = line.strip()
        if st.endswith(r"\\") and "&" in st and "multicolumn" not in st:
            cells = [c.strip() for c in st.rstrip("\\").split("&")]
            if len(cells) == 11:
                if cells[1] in ("0.1", "1.0"):
                    continue
                line = "    " + " & ".join(cells[:9]) + r" \\"
        out.append(line)
    return recaption("\n".join(out), CAP1, r"\label{tab:sweep}")

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", type=Path, default=Path("paper"))
    a = ap.parse_args(); p = a.paper
    t1 = (p / "table1.tex").read_text()
    (p / "table1_short.tex").write_text(short_table1(t1))
    full = drop_last_col(t1, "llrrrrrclrl", "llrrrrrclr").replace(r"\label{tab:sweep}", r"\label{tab:sweep-full}")
    (p / "table1_full_appendix.tex").write_text(recaption(full, CAP_FULL, r"\label{tab:sweep-full}"))
    sh = (p / "shell_Oos_A.tex").read_text()
    sh = re.sub(r" \(\d+/\d+\)", "", sh)  # averages only: drop the seeds-in-favour counts
    (p / "shell_Oos_A_short.tex").write_text(recaption(sh, CAP2, r"\label{tab:shells-A-Oos}"))
    oz = (p / "ozaki_table.tex").read_text()
    oz = drop_last_col(oz, "llrrrrrl", "llrrrrr")
    (p / "ozaki_table_short.tex").write_text(recaption(oz, CAP3, r"\label{tab:ozaki}"))
    print("wrote table1_short.tex table1_full_appendix.tex shell_Oos_A_short.tex ozaki_table_short.tex")

if __name__ == "__main__":
    main()
