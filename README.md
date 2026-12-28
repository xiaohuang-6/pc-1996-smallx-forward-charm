# PC-1996: Predictive Small-$x$ QCD for Far-Forward Charm near $x \sim 10^{-7}$

Partial result for Physics Commons problem **PC-1996** (`PC-001996`), combining small-$x$ hybrid $gg^* \to c\bar{c}$ charm production with a fixed-order LO+$K$-factor proxy via a heuristic additive subtraction model prescription (not differential $\mathcal{O}(\alpha_s^3)$ NLO matching) in the far-forward LHC / FASER / SND@LHC / FPF acceptance (plus separate spectra at $100\text{ TeV}$), model diagnostics for saturation and nuclear ratios, uncertainty decomposition (including complete-sum 7-point scale variation), and a primary-source audit of the card references.

**Claim:** `partial result` (differential $\mathcal{O}(\alpha_s^3)$ NLO+NLL$_x$ matching with resummed heavy-quark coefficient functions, a cutoff-independent unitarized linear baseline, a conserving modified Zhu–Ruan evolution with zero combined gluon+singlet moment, a global small-$x$ + nonlinear PDF refit incorporating Run 3 / FPF data, and first-principles forward charm hadronization / beam-remnant theory remain open).

## Contents

| Path | Description |
| --- | --- |
| `proof.md` | Full technical writeup: kinematics, rcBK vs. rcBFKL evolution & Richardson/GCI convergence, Munier–Peschanski Eq. (38) asymptotics, hybrid $gg^* \to c\bar{c}$ factorization, heuristic additive combination model prescription (with NLO-matching claim withdrawn), separate 100 TeV spectra, complete-sum 7-point scale & $k_{\mathrm{lo}}$/quadrature diagnostics, dilute $(c_A A^{1/3})^{\gamma-1}$ nuclear ratio note, DGLAP/GLR-MQ/Zhu–Ruan split-moment audit, LHCb/FASER/FLArE benchmarks, primary-source audit (`checked_by_calculation` vs. `manual_reading_only`), and limitations. |
| `pc1996_solver.cpp` | Zero-dependency C++17 numerical solver implementing Balitsky & parent-dipole rcBK / linear rcBFKL evolution (RK4/RK2, sub-cell boundary clipping), uniform $r=2.0$ refinement triplet + separate OFAT sweeps, 6th-order Hankel dipole-to-UGD transform, LO DGLAP + GLR-MQ + Zhu–Ruan evolution & split-interval momentum-moment diagnostics, exact Combridge LO & Silvetti–Bonvini partial on-shell hybrid $gg^* \to c\bar{c}$ cross sections, heuristic additive combination prescription, complete-sum 7-point scale variation, $k_{\mathrm{lo}}$/quadrature sensitivity diagnostics, and boosted 3-body / 2-body neutrino decay acceptance projected onto exact detector masses and footprints (disk, centered rectangle, off-axis quadrant square). |
| `analytic_audit.py` | SymPy + 80-dps `mpmath` (`python-flint` Arb when installed) analytic certifications and primary-source audit (6 `checked_by_calculation` items incl. $m_2(P_G)+m_2(P_q)=17/4608$ and $(c_A A^{1/3})^{\gamma-1}$, 7 `manual_reading_only`; zero hardcoded `verified`/`confirmed` booleans). |
| `data/analytic_results.json` | Certified BFKL/Airy/MP constants, Combridge / `2211.10142` / `0101199` checks, split primary-source audit, and 80-row kinematics table ($\sqrt{s} = 13.6, 14, 100$ TeV). |
| `data/rcbk_evolution.json` | True uniform $r=2.0$ refinement triplet (`ref2_coarse`/`med`/`fine`, RK2 vs. RK4), 7 separate OFAT sweeps (`ofat_convergence_runs`), GBW Hankel benchmark, 15 physics runs (AAMQS Tables 1 & 2, VFNS, parent-dipole, linear rcBFKL, fixed $\alpha_s=0.2$, and nuclear $A=14, 184, 208$), dilute per-nucleon dipole ratio diagnostics, and dipole UGD profiles. |
| `data/dglap_zr_evolution.json` | 18 LO DGLAP / GLR-MQ / Zhu–Ruan evolutions across $R \in [0.4, 3.0]\text{ GeV}^{-1}$, literal `arXiv:2312.12993` Eqs. (3)–(6) control, and split-interval gluon/singlet momentum diagnostics (`dglap_moment_split_R0p4_Q100`). |
| `data/charm_and_neutrino.json` | Exact detector mass/footprint specifications (`detector_specs`), differential $d^2\sigma/(dy\,dp_T)$ grids (13.6, 14 TeV heuristic additive combination + clip counts; separate 100 TeV spectra), nuclear diagnostic grids, 21 neutrino-yield spectra, complete-sum 7-point scale variation, and `klo_quad_sensitivity_FASERnu200`. |
| `verify.py` / `verify.sh` | Zero-extra-dependency verification harness (refuses `python3 -O` / `PYTHONOPTIMIZE`, verifies `manifest.json` SHA-256, recomputes analytic identities, enforces $r=2.0$ refinement ratios and exact detector mass/area integrals, cross-checks neutrino integration in Python across all 3 footprint shapes, validates all JSON and Rev-1/Rev-2 invariants strictly, runs 33 tamper-mutation tests). |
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
