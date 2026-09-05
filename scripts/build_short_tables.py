"""Derive the short-paper tables from the generated ones (--paper, default paper/generated/).

  table1.tex      -> table1_short.tex         (lambda = 0.01 and 10 rows; Holm/closure dropped)
                  -> table1_full_appendix.tex (same table, label tab:sweep-full, appendix)
  ozaki_table.tex -> ozaki_table_short.tex    (caption without the fixed-dataset cross-ref)

Run after scripts/build_workshop_table.py and build_extrap_shell_table.py; never edit the
outputs by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

CAP1 = (r"\caption{Held-out MSE (mean over seeds, $\times 10^{-2}$) by region at the two "
        r"$\lambda$ settings where the \mpinsde{}-vs-\base{} contrast has $n=10$, "
        r"$\lambda_{\mathrm{phys}} = 0.01$ and $10$ (the $\lambda = 10$ \phys{} column has $n=5$; "
        r"full sweep: Table~\ref{tab:sweep-full}, Appendix~\ref{app:sweepfull}); \textbf{bold}: "
        r"best in the row. Right: \mpinsde{} vs \base{} paired by seed, relative reduction, seeds "
        r"in favour, verdict (win: gap clears the floor $d_z > 1$) with paired-$t$ $p$. "
        r"Non-physics variants are $\lambda$-independent.}" "\n  ")
CAP3 = (r"\caption{The consistent-likelihood experiment: the Ozaki local-linearisation transition "
        r"density as the data term for every variant, the MIC variants with the segment-boundary "
        r"LNA at $K=50$ (segment length $0.2$), physics variants at "
        r"$\lambda_{\mathrm{phys}}=0.01$; $n = \OzTOzTNSeeds$ seeds, $3000$ epochs, otherwise as "
        r"Table~\ref{tab:sweep}. Held-out MSE ($\times 10^{-2}$) per region (bold: best) with "
        r"each treated variant's relative reduction against \base{} and seeds in favour, paired "
        r"by seed, and the \mpinsde{}-vs-\mic{} contrast; $\dagger$ = the paired gap clears the "
        r"floor.}" "\n  ")
CAP_FULL = (r"\caption{The full physics-weight sweep: held-out MSE (mean over seeds, $\times "
            r"10^{-2}$) by region and $\lambda_{\mathrm{phys}}$; \textbf{bold}: best in the row. "
            r"Right: \mpinsde{} vs \base{} paired by seed, relative reduction, seeds in favour, "
            r"verdict (win: gap clears the floor $d_z > 1$) with the paired-$t$ $p$, and the "
            r"Holm-adjusted sign-flip $p$ over the 27-hypothesis family. Non-physics variants are "
            r"$\lambda$-independent. Seed counts: $\lambda = 1$ (\base{} 10, \phys{} 5, \mic{} "
            r"10, \mpinsde{} 5) and $\lambda = 10$ (\base{} 10, \phys{} 5, \mic{} 10, \mpinsde{} "
            r"10) are unequal; paired tests use the seed intersection.}" "\n  ")


def drop_last_col(src: str, spec_old: str, spec_new: str) -> str:
    """Remove the last tabular column (every row ending in \\\\) and shrink the column spec."""
    out = []
    for line in src.split("\n"):
        st = line.rstrip()
        if st.endswith(r"\\") and "&" in st and not st.lstrip().startswith("%"):
            cells = st[:-2].split("&")
            line = "&".join(cells[:-1]).rstrip() + r" \\"
        out.append(line)
    return "\n".join(out).replace(r"\begin{tabular}{" + spec_old + "}",
                                   r"\begin{tabular}{" + spec_new + "}")


def recaption(src: str, cap: str, label: str) -> str:
    a = src.index(r"\caption{")
    b = src.index(label)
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", type=Path, default=Path("paper/generated"))
    a = ap.parse_args(argv)
    p = a.paper
    t1 = (p / "table1.tex").read_text()
    (p / "table1_short.tex").write_text(short_table1(t1))
    full = drop_last_col(t1, "llrrrrrclrl", "llrrrrrclr")
    full = full.replace(r"\label{tab:sweep}", r"\label{tab:sweep-full}")
    (p / "table1_full_appendix.tex").write_text(
        recaption(full, CAP_FULL, r"\label{tab:sweep-full}"))
    oz = (p / "ozaki_table.tex").read_text()
    oz = drop_last_col(oz, "llrrrrrl", "llrrrrr")
    oz = oz.replace(r"$N$ & region", r"data term & region")
    (p / "ozaki_table_short.tex").write_text(recaption(oz, CAP3, r"\label{tab:ozaki}"))
    print("wrote table1_short.tex table1_full_appendix.tex ozaki_table_short.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
