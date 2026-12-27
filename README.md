# PC-1996: Predictive Small-$x$ QCD for Far-Forward Charm near $x \sim 10^{-7}$

Partial result for Physics Commons problem **PC-1996** (`PC-001996`), addressing matched small-$x$ resummed and fixed-order charm production in the far-forward LHC / FASER / SND@LHC / FPF acceptance, nonlinear gluon saturation effects, uncertainty decomposition, and a primary-source audit of the card references.

**Claim:** `partial result` (full NNLO+NLL$_x$ calculation with resummed heavy-quark coefficient functions, a global small-$x$ + nonlinear PDF refit incorporating Run 3 / FPF data, and first-principles forward charm hadronization / beam-remnant theory remain open).

## Contents

| Path | Description |
| --- | --- |
| `proof.md` | Full technical writeup: kinematics, rcBK vs. rcBFKL evolution & Richardson/GCI convergence, Munier–Peschanski Eq. (38) asymptotics, hybrid $gg^* \to c\bar{c}$ factorization, additive matching, uncertainty decomposition, DGLAP/GLR-MQ/Zhu–Ruan comparison, LHCb/FASER/FLArE benchmarks, primary-source audit (`checked_by_calculation` vs. `manual_reading_only`), and limitations. |
| `pc1996_solver.cpp` | Zero-dependency C++17 numerical solver implementing Balitsky & parent-dipole rcBK / linear rcBFKL evolution (RK4/RK2, sub-cell boundary clipping), 6th-order Hankel dipole-to-UGD transform, LO DGLAP + GLR-MQ + Zhu–Ruan evolution, exact Combridge LO & Silvetti–Bonvini partial on-shell hybrid $gg^* \to c\bar{c}$ cross sections, additive matching, and boosted 3-body / 2-body neutrino decay acceptance integrals. |
| `analytic_audit.py` | SymPy + 80-dps `mpmath` (`python-flint` Arb when installed) analytic certifications and primary-source kernel audit (zero hardcoded `verified`/`confirmed` booleans). |
| `data/analytic_results.json` | Certified BFKL/Airy/MP constants, Combridge / `2211.10142` / `0101199` checks, split primary-source audit, and 80-row kinematics table ($\sqrt{s} = 13.6, 14, 100$ TeV). |
| `data/rcbk_evolution.json` | Grid/rapidity convergence study (`conv_coarse`/`med`/`fine`, RK2 vs. RK4), GBW Hankel benchmark, 15 physics runs (AAMQS Tables 1 & 2, VFNS, parent-dipole, linear rcBFKL, fixed $\alpha_s=0.2$, and nuclear $A=14, 184, 208$), and dipole UGD profiles. |
| `data/dglap_zr_evolution.json` | 18 LO DGLAP / GLR-MQ / Zhu–Ruan evolutions across $R \in [0.4, 3.0]\text{ GeV}^{-1}$ plus literal `arXiv:2312.12993` Eqs. (3)–(6) momentum-drift control. |
| `data/charm_and_neutrino.json` | Differential $d^2\sigma/(dy\,dp_T)$ grids (13.6, 14, 100 TeV), matched and nuclear grids, 21 neutrino-yield spectra (FASER$\nu$ 200 & 9.5 fb$^{-1}$, FASER electronic 176.8 fb$^{-1}$, SND@LHC 250 fb$^{-1}$, FLArE 3 ab$^{-1}$), and 7-point scale / $m_c$ / IC / nuclear uncertainty decomposition. |
| `verify.py` / `verify.sh` | Zero-extra-dependency verification harness (refuses `python3 -O`, verifies `manifest.json` SHA-256, recomputes analytic identities and cross-checks neutrino integration in Python, validates JSON invariants strictly, runs 24 tamper-mutation tests). |
| `check_output.txt` | Byte-exact deterministic stdout captured from double-run verification. |
| `manifest.json` | SHA-256 digests and byte sizes for all tracked files (excluding `manifest.json` itself). |
| `trace/` | Redacted `pc-trace/1` research trajectory (`events.jsonl`, `manifest.json`) exported from the real session log with original UTC timestamps. |
| `log.md` | Concise chronological engineering and verification log. |

## Reproducing

To re-run the verification harness (requires Python 3 with `numpy`, `sympy`, `mpmath`; `python-flint` is optional for Arb interval arithmetic):

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

To recompile and re-run the zero-dependency C++17 solver:

```bash
g++ -O3 -std=c++17 -Wall -Wextra -o pc1996_solver pc1996_solver.cpp
./pc1996_solver data
```

## License

Text and data are licensed under CC BY 4.0; code is licensed under Apache-2.0. No third-party PDFs, LaTeX sources, or private checker scripts are redistributed in this repository.
