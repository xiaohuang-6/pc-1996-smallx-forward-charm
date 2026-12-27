# Predictive Small-$x$ QCD for Far-Forward Charm at Momentum Fractions near $10^{-7}$

**Problem:** Physics Commons `PC-1996` (`PC-001996`)  
**Claim:** `partial result`  
**Contributor:** Xiao Huang (Duke University, ORCID `0000-0002-8680-7029`, GitHub `xiaohuang-6`, role: `solver`)

---

## 1. Scope and Novelty Statement

This submission provides a reproducible, quantitatively controlled **partial result** on `PC-1996`. It directly executes the card's entry point — *matching a small-$x$ resummed charm cross section to fixed order in the far-forward LHC / FASER acceptance and comparing with fixed order* — and extends it to:

1. Exact far-forward charm kinematics at $\sqrt{s} = 13.6$, $14$, and $100\text{ TeV}$ across LHCb, SND@LHC, FASER$\nu$, FASER electronic, and FLArE/FPF acceptances.
2. Certified analytic small-$x$ asymptotics (`SymPy` + 80-dps `python-flint` Arb / `mpmath`) for the LO BFKL saddle, Airy traveling-wave subleading coefficient of Munier–Peschanski (`hep-ph/0310357`, Eq. (38), PDF p. 7), exact Combridge LO $gg/q\bar{q}\to c\bar{c}$, exact partial on-shell reduction of Silvetti–Bonvini (`arXiv:2211.10142`), and the Ball–Ellis (`hep-ph/0101199`) collinear-resummation triple-pole diagnostic in $h(\gamma_1, \gamma_2)$.
3. A zero-dependency C++17 running-coupling Balitsky–Kovchegov (`rcBK`) and linear `rcBFKL` solver with smooth sub-cell half-plane clipping, monotone 2nd-order Richardson / GCI grid convergence ($p_{\mathrm{obs}} = 2.060$, $\mathrm{GCI}_{\mathrm{fine}} = 0.0758\%$), RK2-vs-RK4 verification ($2.894 \times 10^{-5}$), a 6th-order Hankel dipole-to-UGD transform benchmarked against the exact Gaussian GBW formula ($1.15 \times 10^{-5}$ max relative error for $k_T \le 3\text{ GeV}$), 15 proton and nuclear ($^{14}\text{N}$, $^{184}\text{W}$, $^{208}\text{Pb}$) runs using the AAMQS (`arXiv:1012.4408`) Tables 1 and 2 parameter sets, and a per-nucleon area normalization restoring $R_{pA}(k_T \gg Q_{sA}) \to 1$.
4. An 18-run LO DGLAP + GLR-MQ + Zhu–Ruan evolution study built from `arXiv:2312.12993` Table VII (Param 2, $Q_0 = 1.3\text{ GeV}$), isolating both dynamical recombination suppression and a literal momentum-nonconservation discrepancy in the printed equations of `arXiv:2312.12993`.
5. Additive small-$x$ + fixed-order matching of $d^2\sigma/(dy\,dp_T)$ at $13.6$, $14$, and $100\text{ TeV}$, full uncertainty decomposition (7-point scale, $m_c$, AAMQS IC/$\alpha_{\mathrm{fr}}$/VFNS, fragmentation hardness, nuclear $A$), and boosted semileptonic charm-decay neutrino spectra for FASER$\nu$ ($200$ and $9.5\text{ fb}^{-1}$), FASER electronic ($176.8\text{ fb}^{-1}$), SND@LHC ($250\text{ fb}^{-1}$), and FLArE/FPF ($3\text{ ab}^{-1}$, $14\text{ TeV}$), cross-checked independently in Python.
6. A split primary-source audit (`checked_by_calculation` vs. `manual_reading_only`) with zero hardcoded verification booleans.

**Why `partial result`:** This work does not implement a full NNLO+NLL$_x$ Monte Carlo calculation with resummed NLO heavy-quark coefficient functions, does not perform a global PDF refit combining HERA, LHCb, and FASER/FPF data, and does not provide a first-principles theory of forward charm hadronization / beam-remnant color reconnection. Those components remain open.

Prior-submission check on `OpenRSI-Foundation/physics-commons` (`--state all`): zero prior issues matched `PC-1996`, `2312.12993`, or proton–proton far-forward charm neutrino production (only unrelated issues shared the broad Snowmass reference `2211.11084`, and issue `#8016` treats `PC-11337`, $e+\mathrm{Au}$ DIS).

---

## 2. Exact Far-Forward Charm Kinematics

For a charm quark of mass $m_c$, transverse momentum $p_T$, and rapidity $y$ in $pp$ collisions at center-of-mass energy $\sqrt{s}$, with $m_T = \sqrt{p_T^2 + m_c^2}$, the recoil parton rapidity $y_4$ satisfies $x_1 = (m_T/\sqrt{s})(e^y + e^{y_4}) \le 1$, so $y_4 \le \ln(\sqrt{s}/m_T - e^y)$. Because $x_2 = (m_T/\sqrt{s})(e^{-y} + e^{-y_4})$ decreases strictly with $y_4$, the exact kinematic minimum momentum fraction $x_{2,\min}$ occurs at the recoil ceiling:
$$x_{2,\min}(y, p_T) = \frac{m_T}{\sqrt{s}}\left(e^{-y} + \frac{1}{\sqrt{s}/m_T - e^y}\right).$$
The symmetric-pair benchmark ($y_4 = y$, valid only when $x_{1,\mathrm{sym}} = 2(m_T/\sqrt{s})e^y \le 1$) is $x_{2,\mathrm{sym}} = 2(m_T/\sqrt{s})e^{-y}$. Selected rows from the 80-row table in `data/analytic_results.json` ($m_c = 1.5\text{ GeV}$):

| $\sqrt{s}$ (TeV) | $p_T$ (GeV) | $y$ | $\eta$ | $E_c$ (GeV) | $x_{2,\min}$ | $x_{2,\mathrm{sym}}$ | $x_{1,\mathrm{sym}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13.6 | 0.5 | 4.50 | 5.6512 | 71.17 | $1.305 \times 10^{-6}$ | $2.583 \times 10^{-6}$ | $2.093 \times 10^{-2}$ |
| 13.6 | 0.5 | 7.20 | 8.3513 | 1058.91 | $1.028 \times 10^{-7}$ | $1.736 \times 10^{-7}$ | $3.114 \times 10^{-1}$ |
| 13.6 | 0.5 | 7.82 | 8.9713 | 1968.44 | $6.572 \times 10^{-8}$ | $9.339 \times 10^{-8}$ | $5.790 \times 10^{-1}$ |
| 13.6 | 0.5 | 8.76 | 9.9113 | 5039.18 | $7.044 \times 10^{-8}$ | — | — |
| 13.6 | 1.5 | 7.82 | 8.1666 | 2640.94 | $1.024 \times 10^{-7}$ | $1.253 \times 10^{-7}$ | $7.767 \times 10^{-1}$ |
| 14.0 | 0.5 | 7.82 | 8.9713 | 1968.44 | $6.310 \times 10^{-8}$ | $9.072 \times 10^{-8}$ | $5.624 \times 10^{-1}$ |
| 100.0 | 1.5 | 8.76 | 9.1066 | 6760.77 | $3.848 \times 10^{-9}$ | $6.656 \times 10^{-9}$ | $2.704 \times 10^{-1}$ |
| 100.0 | 0.0 | 7.82 | $\infty$ | 1867.43 | $6.258 \times 10^{-9}$ | $1.205 \times 10^{-8}$ | $7.470 \times 10^{-2}$ |

(For $m_c = 1.3\text{ GeV}$, $p_T = 1.5\text{ GeV}$, $\sqrt{s}=100\text{ TeV}$, $y=8.76$: $x_{2,\min} = 3.565 \times 10^{-9}$; at $y=9.17$: $x_{2,\min} = 2.553 \times 10^{-9}$.) In the FASER ($\eta \gtrsim 8.76$) and FLArE ($\eta \gtrsim 7.82$) acceptances at $\sqrt{s} = 13.6\text{–}14\text{ TeV}$, forward charm directly samples $x_2 \approx 6 \times 10^{-8}$ to $3 \times 10^{-7}$ while simultaneously probing high $x_1 \sim 0.3\text{–}0.8$. At $\sqrt{s} = 100\text{ TeV}$, the same angular region reaches $x_2 < 10^{-8}$.

---

## 3. Certified Small-$x$ Asymptotics and Matrix-Element Checks

All symbolic and arbitrary-precision checks are implemented in `analytic_audit.py` and re-executed live inside `verify.py` (using `python-flint 0.9.0` Arb at 80 dps when installed, with automatic 80-dps `mpmath` fallback).

### 3.1 LO BFKL Saddle and Munier–Peschanski Traveling Wave

With $\chi_0(\gamma) = 2\psi(1) - \psi(\gamma) - \psi(1-\gamma)$, we verify $\chi_0(1/2) = 4\ln 2$ (Arb interval bound $1.56 \times 10^{-80}$), symmetry $\chi_0(0.31) = \chi_0(0.69)$, and the saturation saddle condition $\gamma_s \chi_0'(\gamma_s) = \chi_0(\gamma_s)$ (`hep-ph/0310357`, Eq. (31), PDF p. 7) via bracketed Arb sign-change certification on $[\gamma_s - 10^{-40}, \gamma_s + 10^{-40}]$:

- $\gamma_s = 0.6275491210458556292439$, dipole anomalous dimension $\gamma_c = 1 - \gamma_s = 0.3724508789541443707561$
- $v_c = \chi_0(\gamma_s)/\gamma_s = 4.883391359777897145284$, $\chi_0(\gamma_s) = 3.064567955551545092399$, $\chi_0''(\gamma_s) = 48.51764642855610863166$
- First negative Airy zero $\mathrm{Ai}(\xi_1) = 0$: $\xi_1 = -2.338107410459767038489$ (residual $1.47 \times 10^{-88}$)
- Fixed-coupling $\alpha_s = 0.2$ asymptotic speed: $\lambda_s = (\alpha_s N_c / \pi) v_c = 0.932659$, Pomeron intercept $\alpha_P - 1 = (\alpha_s N_c/\pi) 4\ln 2 = 0.529525$.

From `hep-ph/0310357` Eq. (38) (PDF p. 7), with $\bar\alpha_s(Q^2) = 1/(b\ln(Q^2/\Lambda^2))$ and $b = (11 - \frac{2}{3}n_f)/12$:
$$\ln\!\frac{Q_s^2(Y)}{\Lambda^2} = \sqrt{\frac{2v_c}{b}\,Y} + \frac{3}{4}\,\xi_1 \left(\frac{\chi_0''(\gamma_s)}{\sqrt{2 b \gamma_s \chi_0(\gamma_s)}}\right)^{1/3} Y^{1/6} + \mathcal{O}(1).$$
For $n_f = 3$: $c_{\mathrm{lead}} = 3.608653$, $c_{\mathrm{sub}} = -5.360528$, yielding $\lambda_{\mathrm{eff}}(Y = 11.5129) = 0.5318 - 0.1166 = 0.4152$ (for $n_f = 4$: $c_{\mathrm{lead}} = 3.750222$, $c_{\mathrm{sub}} = -5.429730$, $\lambda_{\mathrm{eff}} = 0.4345$; for $n_f = 5$: $c_{\mathrm{lead}} = 3.909877$, $c_{\mathrm{sub}} = -5.505713$, $\lambda_{\mathrm{eff}} = 0.4564$). Notice the exact $\frac{3}{4}$ prefactor in Eq. (38) gives a substantial negative Airy finite-$Y$ correction that drives the asymptotic rcBK speed down toward the HERA-evolved value $\lambda_{\mathrm{eff}} \approx 0.26\text{–}0.28$.

### 3.2 Hard Subprocesses and Resummation Stability

- **Combridge LO $gg, q\bar{q} \to c\bar{c}$:** Integrated analytically with `SymPy` against the closed-form total partonic cross sections; $gg$ agrees to $1.09 \times 10^{-252}$ at 80 dps, and $q\bar{q}$ vanishes identically.
- **Silvetti–Bonvini (`arXiv:2211.10142`) partial on-shell $gg^* \to c\bar{c}$:** Taking $\xi_1 = k_T^2/\hat{s} \to 0$ with azimuthal averaging $\langle\cos^2\phi\rangle = 1/2$ reduces both the Abelian and non-Abelian matrix elements (`Mab_on`, `Mnab_on`) identically to Combridge LO $gg \to c\bar{c}$ (`ratio - 1 == 0` symbolically).
- **Ball–Ellis (`hep-ph/0101199`) CCH impact factor $h(\gamma_1, \gamma_2)$:** We verify $h(0,0) = 181/270$ (err $0.0$) and $h'(0,0) = 7291/4050$ (err $3.34 \times 10^{-52}$). Evaluating at the dipole saddle anomalous dimension $\gamma_c = 0.372451$ demonstrates why **hybrid** ($gg^*$) factorization is markedly better behaved than double-off-shell ($g^*g^*$) factorization:

| $\gamma$ | $h(\gamma, 0) / h(0, 0)$ (hybrid) | $h(\gamma, \gamma) / h(0, 0)$ (double off-shell) |
| ---: | ---: | ---: |
| 0.000000 | 1.0000 | 1.0000 |
| 0.100000 | 1.3374 | 1.8506 |
| 0.200000 | 1.8742 | 4.1764 |
| 0.300000 | 2.7675 | 13.1707 |
| 0.372451 ($\gamma_c$) | **3.8112** | **47.2616** |
| 0.400000 | 4.3451 | 95.1433 |
| 0.450000 | 5.5950 | 728.8721 |

The hybrid kernel stays mild ($\sim 3.8\times$) at the saturation front, whereas the double-off-shell kernel suffers a severe triple-pole enhancement at $\gamma_1 + \gamma_2 \to 1$ ($\sim 47.3\times$ at $\gamma_c$ and $729\times$ at $\gamma = 0.45$).

---

## 4. Running-Coupling BK vs. Linear rcBFKL Evolution

We solve the Balitsky–Kovchegov equation (`arXiv:1012.4408`, Eq. (2.7), PDF p. 6) with the Balitsky running-coupling kernel (Eq. (2.8), PDF p. 6) and the 1-loop QCD coupling with $n_f = 3$ fixed or VFNS $n_f = 3, 4, 5$ matching (Eqs. (2.9)–(2.12), PDF pp. 6–7; continuity errors $< 10^{-81}$ at $m_c = 1.27\text{ GeV}$ and $m_b = 4.20\text{ GeV}$). Dipole symmetry $|\vec r - \vec r_1| \le r_1$ is folded onto the half-plane with smooth sub-cell clipping in `pc1996_solver.cpp`.

### 4.1 Numerical Convergence, Richardson Extrapolation, and GBW Hankel Benchmark

Evaluated at $Y = 11.512925$ ($x = 10^{-7}$, `AAMQS_MV_e` setup, $N(r_s) = 1 - e^{-1/2}$ definition):

| Run $(N_r, N_\theta, \Delta Y, \text{integrator})$ | $Q_{s,1}^2$ ($\text{GeV}^2$) | $Q_{s,2}^2$ ($\text{GeV}^2$) | $\lambda_{\mathrm{eff}}$ |
| --- | ---: | ---: | ---: |
| `conv_coarse` (100, 20, 0.10, RK4) | 3.261835 | 2.046905 | 0.25605 |
| `conv_med` (150, 28, 0.05, RK4) | 3.288227 | 2.061598 | 0.25673 |
| `conv_fine` (200, 36, 0.025, RK4) | 3.294558 | 2.064829 | 0.25697 |
| `conv_rk2` (150, 28, 0.05, RK2) | 3.288132 | 2.061544 | 0.25673 |

Convergence is strictly monotone with $|Q_c - Q_m| / |Q_m - Q_f| = 0.026392 / 0.006331 = 4.169$, giving observed convergence order **$p_{\mathrm{obs}} = 2.060$**, Richardson-extrapolated value $Q_{s,1,\mathrm{Rich}}^2 = 3.296556\text{ GeV}^2$, **$\mathrm{GCI}_{\mathrm{med}} = 0.3166\%$**, **$\mathrm{GCI}_{\mathrm{fine}} = 0.0758\%$**, and RK2-vs-RK4 relative difference **$2.894 \times 10^{-5}$**.

For the dipole-to-UGD transform $\mathcal{F}_{\mathrm{dip}}(x, k_T^2) = \frac{N_c \sigma_0 k_T^2}{8\pi^2 \alpha_s(k_T^2)} \int_{-\infty}^{\infty} du\, J_0(k_T e^u)\, \frac{d^2 N}{du^2}$ (computed via 6th-order central finite differences and adaptive 16-point Gauss–Legendre panels), benchmarking against the exact analytical GBW transform $\mathcal{F}_{\mathrm{GBW}} = \frac{N_c \sigma_0}{4\pi^2 \alpha_s}\frac{k_T^4}{Q_s^2}e^{-k_T^2/Q_s^2}$ on $k_T \in \{0.2, 0.5, 1.0, 2.0, 3.0\}\text{ GeV}$ achieves maximum relative error **$1.151 \times 10^{-5}$**.

### 4.2 Physics Ensemble at $x = 10^{-7}$ ($Y = 11.5129$) and $x = 10^{-8}$ ($Y = 13.8155$)

Using AAMQS (`arXiv:1012.4408`) Tables 1 and 2 parameters (PDF pp. 11 and 13):

| Evolution Run | $Q_{s,1}^2(10^{-7})$ ($\text{GeV}^2$) | $Q_{s,2}^2(10^{-7})$ ($\text{GeV}^2$) | $\lambda_{\mathrm{eff}}(10^{-7})$ | $Q_{s,1}^2(10^{-8})$ ($\text{GeV}^2$) |
| --- | ---: | ---: | ---: | ---: |
| `AAMQS_MV_e` ($n_f=3$, $\alpha_{\mathrm{fr}}=0.7$) | 3.2869 | 2.0607 | 0.2567 | 5.9338 |
| `AAMQS_MV_g` ($n_f=3$, $\alpha_{\mathrm{fr}}=1.0$) | 3.2251 | 2.0115 | 0.2585 | — |
| `AAMQS_MV_hprime` ($n_f=3$, $\Lambda_{m_\tau}$) | 4.5621 | 2.8761 | 0.2851 | — |
| `AAMQS_GBW_a` ($n_f=3$, GBW IC) | 2.9690 | 1.8569 | 0.2617 | — |
| `AAMQS_MV_e_VFNS` (VFNS) | 4.2322 | 2.5646 | 0.2863 | — |
| `AAMQS_MV_e_PARENT` (parent-dipole kernel) | 10.2117 | 6.5682 | 0.3075 | — |
| `AAMQS_MV_e_LIN` (linear rcBFKL) | 1652.5618 | 2036.7604 | 0.9404 | 14520.3788 |
| `FIXED_AS02` (fixed $\alpha_s = 0.2$) | 52.4388 | 22.0284 | 0.7111 | 283.0352 |
| `AAMQS_MV_heavy_e` (VFNS, baseline) | **3.8797** | **2.3414** | **0.2737** | **7.2830** |
| `AAMQS_MV_heavy_h` (VFNS, $\alpha_{\mathrm{fr}}=1.0$) | 3.4976 | 2.0995 | 0.2731 | — |
| `AAMQS_MV_heavy_e_LIN` (linear rcBFKL) | 491.0064 | 593.1129 | 0.8202 | — |
| `NUC_N14_c1` ($^{14}\text{N}$, $c_A=1.0$) | 8.8434 | 5.3688 | 0.2565 | — |
| `NUC_W184_c1` ($^{184}\text{W}$, $c_A=1.0$) | 19.9382 | 12.1937 | 0.2405 | 34.8566 |
| `NUC_W184_c05` ($^{184}\text{W}$, $c_A=0.5$) | 10.3371 | 6.2837 | 0.2533 | — |
| `NUC_Pb208_c1` ($^{208}\text{Pb}$, $c_A=1.0$) | 20.7288 | 12.6821 | 0.2398 | 36.1812 |

At $x = 10^{-7}$, the baseline proton saturation scale $Q_{s,1}^2 = 3.880\text{ GeV}^2$ already exceeds $m_c^2 = 2.25\text{ GeV}^2$. Un-unitarized linear evolution drives `AAMQS_MV_heavy_e_LIN` to $Q_{s,1}^2 = 491\text{ GeV}^2$ with unphysical dipole values $N > 1$, causing wild negative oscillations in the Hankel transform ($\mathcal{F}_{\mathrm{dip,LIN}} \in [-1.94 \times 10^3, +2.67 \times 10^3]$ at $Y = 11.51$), whereas saturated `AAMQS_MV_heavy_e` remains strictly positive ($\mathcal{F}_{\mathrm{dip}} \in [3.12 \times 10^{-4}, 140.7]$). For fixed $\alpha_s = 0.2$, the measured speed $\lambda_{\mathrm{eff}}(11.51) = 0.7111$ matches the Munier–Peschanski finite-$Y$ fixed-coupling prediction $0.9327 - 3/(2\gamma_s Y) = 0.7246$ within $1.9\%$.

---

## 5. LO DGLAP, GLR-MQ, and Zhu–Ruan Recombination Comparison

Using the Param 2 ($Q_0 = 1.3\text{ GeV}$) initial condition from `arXiv:2312.12993` Table VII (PDF p. 20) evolved to $Q = 100\text{ GeV}$ (`data/dglap_zr_evolution.json`):

| Run | Momentum sum ($Q = 100\text{ GeV}$) | $xg(x=10^{-7}, Q=10\text{ GeV})$ | $xg / xg_{\mathrm{lin}}$ |
| --- | ---: | ---: | ---: |
| `linear_R3p0` | 0.999064 | 196.649 | 1.000 |
| `glrmq_fixedIC_R0.4` | 0.766241 | 13.585 | 0.069 |
| `glrmq_fixedIC_R0.6` | 0.836014 | 23.281 | 0.118 |
| `zrcorr_fixedIC_R0.4` ($m_2 = 0$) | **1.002403** | **105.028** | **0.534** |
| `zrcorr_fixedIC_R0.6` ($m_2 = 0$) | 1.000606 | 141.845 | 0.721 |
| `zrcorr_fixedIC_R1.0` ($m_2 = 0$) | 0.999632 | 173.134 | 0.880 |
| `zrcorr_fixedIC_R3.0` ($m_2 = 0$) | 0.999128 | 193.787 | 0.985 |
| `zr_literal_eq3_6_R0p4` (literal printed) | **0.915918** | 27.181 | 0.138 |

At fixed initial condition, uncompensated GLR-MQ (`-G^2`) violates momentum conservation by $-23.4\%$ at $R = 0.4\text{ GeV}^{-1}$ and requires a positivity clamp to avoid divergence. The momentum-conserving Zhu–Ruan kernel ($m_2 = 0$ scaling) preserves $\int dx\, x(\Sigma + G)$ to $0.24\%$ while suppressing $xg(10^{-7}, 10\text{ GeV})$ by $46.6\%$ at $R = 0.4\text{ GeV}^{-1}$ (and smoothly converging to linear DGLAP as $R \to 3\text{ GeV}^{-1}$). By contrast, integrating the literally printed `arXiv:2312.12993` Eqs. (3)–(6) loses **$-8.41\%$** of proton momentum by $Q = 100\text{ GeV}$, numerically confirming the symbolic moment audit in Section 8.

---

## 6. Matched Far-Forward Charm Cross Sections and Nuclear Shadowing

We combine the collinear fixed-order charm calculation (LO Combridge $gg + q\bar{q}$ with `K_NLO_FO = 2.5`, matching the high-energy $K$-factor scale of `arXiv:2306.01578`) and the hybrid $k_T$-factorization cross section (using exact `arXiv:2211.10142` partial on-shell $gg^* \to c\bar{c}$ folded with $\mathcal{F}_{\mathrm{dip}}(x_2, k_T^2)$ and DGLAP $x_1 g(x_1, \mu_F)$) via additive double-counting subtraction:
$$\frac{d^2\sigma_{\mathrm{matched}}}{dy\,dp_T} = \max\!\left(0,\; K_{\mathrm{NLO}}\frac{d^2\sigma_{\mathrm{LO}}}{dy\,dp_T} + \frac{d^2\sigma_{\mathrm{hyb}}(\mathcal{F}_{\mathrm{dip}})}{dy\,dp_T} - \frac{d^2\sigma_{\mathrm{LO,dip}}(xg_{\mathrm{dip}})}{dy\,dp_T}\right),$$
where $xg_{\mathrm{dip}}(x_2, \mu_F) = \int^{\mu_F^2} \frac{dk_T^2}{k_T^2}\,\mathcal{F}_{\mathrm{dip}}(x_2, k_T^2)$ subtracts the exact collinear overlap of the dipole gluon density.

### 6.1 Integrated Single-Charm Cross Sections at $\sqrt{s} = 13.6\text{ TeV}$ (mb)

| Model | $y \in [2.0, 4.5]$ | $y \in [4.0, 4.5]$ | $y \in [7.0, 8.0]$ | $y \in [2.0, 9.8]$ |
| --- | ---: | ---: | ---: | ---: |
| `lo_collinear` | 0.1732 | 0.0303 | 0.00276 | 0.2598 |
| `fo_nlo_proxy` ($K = 2.5$) | 0.4329 | 0.0758 | 0.00689 | 0.6495 |
| `hyb_rcbk_heavy_e` (sat., no $K$) | 0.3576 | 0.0637 | 0.00349 | 0.5304 |
| `hyb_rcbfkl_heavy_e` (linear, no $K$) | 1.4975 | 0.4247 | 0.11272 | 3.7260 |
| `sub_lo_dip_heavy_e` | 0.1538 | 0.0257 | 0.00150 | 0.2222 |
| **`matched_sat_heavy_e`** | **0.6367** | **0.1138** | **0.00888** | **0.9577** |
| `hyb_rcbk_W184` (per nucleon) | 0.2051 | 0.0329 | 0.00134 | 0.2843 |
| `hyb_rcbk_Pb208` (per nucleon) | 0.2020 | 0.0323 | 0.00131 | 0.2796 |

Key diagnostic at $(y = 7.2, p_T = 0.5\text{ GeV})$:
- **Saturated matching:** `fo_nlo_proxy = 7.106e-3`, `hyb_rcbk_heavy_e = 4.975e-3`, `sub_lo_dip_heavy_e = 2.009e-3` $\Rightarrow$ `matched_sat_heavy_e = 1.007e-2 mb/GeV` ($+41.7\%$ over fixed-order proxy).
- **Linear breakdown:** `hyb_rcbfkl_heavy_e = 1.923e-1` vs. `sub_lo_dip_lin_heavy_e = 3.625e-1` $\Rightarrow$ `matched_lin_heavy_e = 0.000`. Because un-unitarized linear evolution oscillates negative in $\mathcal{F}_{\mathrm{dip}}$ (omitted when clamping $\mathcal{F}_2 \le 0$ in the hybrid channel) while positive spikes dominate $xg_{\mathrm{dip}}$, additive matching collapses unless nonlinear saturation restores unitarity.

### 6.2 Per-Nucleon Nuclear Shadowing $R_{pA} = \sigma_{\mathrm{hyb}}(pA) / \sigma_{\mathrm{hyb}}(pp)$ ($\sqrt{s} = 13.6\text{ TeV}$)

With $\sigma_{0,\mathrm{eff}} = \sigma_{0,p}/(c_A A^{1/3})$, $R_{pA} \to 1$ in the dilute limit while displaying genuine saturation shadowing at small $x_2$ and low $p_T$:

| $(y, p_T\text{ [GeV]})$ | $^{14}\text{N}/p$ | $^{184}\text{W}/p$ | $^{208}\text{Pb}/p$ |
| --- | ---: | ---: | ---: |
| (4.5, 0.3) | 0.6621 | 0.4218 | 0.4123 |
| (4.5, 3.5) | 0.7735 | 0.5721 | 0.5630 |
| (7.2, 0.5) | 0.6256 | 0.3770 | 0.3675 |
| (7.2, 3.5) | 0.7034 | 0.4679 | 0.4580 |
| (8.0, 0.5) | 0.6116 | 0.3604 | 0.3509 |

### 6.3 Extreme Small-$x$ Reach at FCC-hh ($\sqrt{s} = 100\text{ TeV}$, $p_T = 1.5\text{ GeV}$)

| $y$ | LO (mb/GeV) | `hyb_rcbk` (mb/GeV) | `hyb_rcbfkl` (mb/GeV) | sat / lin | $^{208}\text{Pb}/p$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6.0 | $4.277 \times 10^{-2}$ | $7.712 \times 10^{-2}$ | $5.889 \times 10^{0}$ | 0.0131 | 0.3421 |
| 7.0 | $3.362 \times 10^{-2}$ | $6.213 \times 10^{-2}$ | $8.887 \times 10^{0}$ | 0.0070 | 0.3247 |
| 8.0 | $2.080 \times 10^{-2}$ | $3.781 \times 10^{-2}$ | $7.847 \times 10^{0}$ | 0.0048 | 0.3093 |
| 9.0 | $4.603 \times 10^{-3}$ | $6.687 \times 10^{-3}$ | $1.754 \times 10^{0}$ | 0.0038 | 0.2965 |
| 10.0 | $1.096 \times 10^{-4}$ | $4.896 \times 10^{-5}$ | $1.596 \times 10^{-2}$ | 0.0031 | 0.2837 |

---

## 7. Forward Neutrino Yields, Uncertainty Decomposition, and Data Comparison

Charm quarks are fragmented collinearly (Peterson $\epsilon = 0.035$ baseline, $\epsilon = 0.015$, moderate Lund-like proxy $z = 0.90$, delta $z = 1.00$, and beam-remnant drag proxy $z = 1.08$ with fixed $p_{T,H} = p_{T,c}$), decayed using PDG 2024 charm fractions and branching ratios ($D^0$: $0.606 \times 0.0649$, $D^+$: $0.244 \times 0.1607$, $D_s^+$: $0.081 \times 0.0650$ for $\nu_e$ and $0.081 \times 0.0535$ for $D_s^+ \to \tau^+\nu_\tau$, $\Lambda_c^+$: $0.061 \times 0.0395$), folded with exact boosted solid-angle cone overlap into $[\eta_{\min}, \eta_{\max}]$, and multiplied by the isoscalar CC DIS cross section $\bar\sigma_{\mathrm{CC}} = 0.505 \times 10^{-38} E_\nu\text{ cm}^2$ (plus threshold suppression for $\nu_\tau$) over $E_\nu \in [100, 6800]\text{ GeV}$. The C++ integrator is cross-checked directly against an independent Python Gauss–Legendre implementation in `verify.py` (agreeing to $< 10^{-5}$ relative error across $z = 0.90, 1.00, 1.08$).

### 7.1 Detector Yields (CC Interactions, $E_\nu \in [100, 6800]\text{ GeV}$)

| Detector / Model | $\nu_e + \bar{\nu}_e$ | $\nu_\tau + \bar{\nu}_\tau$ |
| --- | ---: | ---: |
| FASER$\nu$ ($200\text{ fb}^{-1}$, $\eta > 8.76$): `fo_peterson` | 24.10 | 1.31 |
| FASER$\nu$ ($200\text{ fb}^{-1}$): `hyb_sat_peterson` (`MV_heavy_e`) | 9.70 | 0.42 |
| FASER$\nu$ ($200\text{ fb}^{-1}$): `hyb_lin_peterson` (`MV_heavy_e_LIN`) | 313.02 | 14.84 |
| FASER$\nu$ ($200\text{ fb}^{-1}$): `hyb_sat_z090` / `delta` / `remnant(z=1.08)` | 17.12 / 23.49 / 29.39 | 0.77 / 1.12 / 1.46 |
| FASER$\nu$ ($200\text{ fb}^{-1}$): **`matched_sat_pet`** | **29.71** | **1.54** |
| FASER$\nu$ ($200\text{ fb}^{-1}$): `matched_sat_delta` | 70.41 | 4.00 |
| FASER$\nu$ ($200\text{ fb}^{-1}$): `mve_sat_pet` / `mve_lin_pet` | 16.20 / 2675.25 | 0.69 / 129.30 |
| FASER$\nu$ ($9.5\text{ fb}^{-1}$, $324.1\text{ kg}$): `matched_sat_pet` / `fo_pet` | **1.24** / 1.01 | 0.064 / 0.055 |
| FASER electronic ($176.8\text{ fb}^{-1}$, $\eta > 9.17$): `matched_sat_pet` | **10.35** | 0.55 |
| SND@LHC ($250\text{ fb}^{-1}$, $7.2 < \eta < 8.7$): `matched_sat_pet` / `fo_pet` | 319.20 / 245.94 | 13.81 / 10.85 |
| FLArE/FPF ($3\text{ ab}^{-1}$, $14\text{ TeV}$, $\eta > 7.82$): `matched_sat_pet` / `fo_pet` | 1396.55 / 1108.11 | 69.21 / 56.76 |

### 7.2 Uncertainty Decomposition (FASER$\nu$ $200\text{ fb}^{-1}$, $\nu_e$ Yield)

| Source | Fixed-Order Proxy (`fo_pet`) | Hybrid `rcBK` (`MV_heavy_e`) | Spread Ratio |
| --- | --- | --- | ---: |
| 7-point scale $(\mu_R, \mu_F) \in \{0.5, 1, 2\}$ | $[15.25, 64.33]$ (central $24.10$) | $[5.58, 18.77]$ (central $9.70$) | 4.22× (FO) / 3.36× (hyb) |
| Charm mass $m_c \in [1.27, 1.70]\text{ GeV}$ | $[13.27, 52.01]$ | $[4.97, 23.06]$ | 3.92× (FO) / 4.64× (hyb) |
| AAMQS proton IC (6 HERA fits) | — | $[9.70, 16.42]$ | 1.69× |
| Fragmentation ($\epsilon = 0.035$ to $z = 1.08$) | $[24.10, 56.83]$ (to $z=1$) | $[9.70, 29.39]$ | 3.03× (hyb) |
| Nuclear target (`Pb208`, `W184`, `W184 c=0.5`, `N14`) | — | `3.65, 3.74, 5.61, 6.15` | up to 2.66× suppression |
| **Nonlinear saturation** (`sat / lin`) | — | `9.70 / 313.02` (`heavy_e`), `16.20 / 2675.25` (`MV_e`) | **32.3× / 165.1×** |

### 7.3 Honest Comparison to LHCb and FASER Measurements / Published Predictions

- **Normalization gap relative to LHCb & `arXiv:2309.12793`:** Our `matched_sat_heavy_e` single-charm cross section in $y \in [2.0, 4.5]$ ($0.637\text{ mb}$) sits below the LHCb 13 TeV $D^0$ measurement ($\sim 1.7\text{ mb}$ single-$c$ equivalent) by a factor of $\sim 2.7$ because we use the un-tuned LO `arXiv:2312.12993` Table VII Param 2 PDF ($xg(10^{-4}, 3\text{ GeV}) = 10.9$) rather than NNPDF3.1sx+LHCb, and because holding $p_{T,H} = p_{T,c}$ in Peterson fragmentation softens $\eta_H$ relative to Lund string / color-reconnection hadronization. Correspondingly, our `FASERnu200_matched_sat_pet` yields $29.7\,\nu_e$ (and `matched_sat_delta`: $70.4\,\nu_e$), compared to `arXiv:2309.12793`'s $439^{+757}_{-201}\,\nu_e$ ($426^{+733}_{-194}\,\nu_\mu$, $25^{+40}_{-11}\,\nu_\tau$ at $200\text{ fb}^{-1}$) and `arXiv:2306.01578`'s $\sim 4000\,\nu_e$ ($150\text{ fb}^{-1}$ with Pythia 8 QCD-inspired color reconnection — note the factor $\sim 9$ spread already exists between those two published papers!).
- **FASER Run 3 data context (`manual_reading_only`):** `arXiv:2507.23552` ($9.5\text{ fb}^{-1}$, $324.1\text{ kg}$, $\eta \ge 8.76$) observed $5\,\nu_e$ vs. $4.08$ expected ($1.54$ charm; our `FASERnu9p5_matched_sat_pet = 1.24`, without detector efficiency factors); `arXiv:2604.16244` ($176.8\text{ fb}^{-1}$ electronic detector) observed $65 \pm 12\,\nu_e$ vs. $42 \pm 27$ expected ($5.5\sigma$); `arXiv:2412.03186` ($65.6\text{ fb}^{-1}$) measured $338.1 \pm 19.0 \pm 8.8$ $\nu_\mu$ CC (vs. $298.4 \pm 42.6$ expected, mostly light hadrons); `arXiv:2507.06022` reports NN$\nu$flux 20–40% above EPOS+POWHEG. Our results emphasize that **saturation, PDF normalization at high $x_1$, and forward hadronization** dominate the current forward-charm neutrino flux uncertainty budget.

---

## 8. Primary-Source Audit

Every audit item is strictly categorized into `checked_by_calculation` (recomputed dynamically in `analytic_audit.py` and `verify.py`) or `manual_reading_only` (no hardcoded booleans). Only PDF-printed equation/table numbers are cited.

### 8.1 `checked_by_calculation` (5 Symbolic/Numerical Findings)

1. **`arXiv:2312.12993` Eqs. (3)–(6), (8)–(9) (PDF pp. 3–4):** With $z = x/(2x_1) \in [0, 1]$, $z f(z)/(1-z)$ is symmetric under $z \leftrightarrow 1-z$, so the $m_2$ moment vanishes (`0`) while the actual printed momentum moment $m_1$ (`d/dlnQ^2 int dx xG`) for $P^{GG\to G}$ equals **`-1899/256` $\ne 0$**. Confirmed numerically by `-8.41%` momentum loss in `zr_literal_eq3_6_R0p4` vs. `+0.24%` in corrected `zrcorr_fixedIC_R0.4`.
2. **`hep-ph/9907330` Eqs. (19.a)–(19.b) & `hep-ph/0406213` Table 1 vs. `arXiv:2312.12993` Eq. (5):** Original Zhu–Ruan $P^{GG\to G}$ also satisfies $m_2 = 0$ with $m_1 = -627/256 \ne 0$, and differs functionally from `arXiv:2312.12993` Eq. (5) (ratio `141/77` at $z = 1/2$, `33/8` as $z \to 0$).
3. **`arXiv:2312.12993` Eq. (6) vs. `hep-ph/9907330` Eq. (19.d) vs. `hep-ph/0102025` Eq. (`coef`):** Three-way polynomial mismatch in $P^{GG\to q\bar{q}}$: $(34z^2-51z+38)/192$ vs. $(14z^2-21z+18)/96$ vs. $(14z^2-3z+18)/96$ (`2312/9907 = 21/22` at $z=1/2$); none of the separate moments $m_0, m_1, m_2$ vanish (`2312`: `-101/768`, `-23/2304`, `17/4608`; `9907`: `-17/128`, `-13/1152`, `7/2304`; `0102`: $m_1 = -13/1152$, $m_2 = 25/2304$).
4. **`arXiv:2312.12993` Table VII (PDF p. 20), $R = 0.6\text{ GeV}^{-1}$:** Valence polynomial $1 + 232.987381 x - 238.165353 x^2$ crosses zero at $x = 0.982532$ and becomes negative (`-1.768355` at $x = 0.99$).
5. **`arXiv:1012.4408` Eqs. (2.9)–(2.12) (PDF pp. 6–7):** 1-loop VFNS matching ($\alpha_s(m_Z) = 0.118$) gives $\Lambda_5 = 0.08783$, $\Lambda_4 = 0.11967$, $\Lambda_3 = 0.14256\text{ GeV}$ with continuity errors $5.27 \times 10^{-82}$ at $m_c$ and $2.64 \times 10^{-82}$ at $m_b$.

### 8.2 `manual_reading_only` (7 Items)

1. `arXiv:2312.12993` Sec. III (PDF p. 9): prints inverted inelasticity $y = s/(xQ^2)$ instead of $y = Q^2/(xs)$ (cf. `arXiv:1012.4408` Eq. (2.1), PDF p. 5).
2. `arXiv:2312.12993` Eqs. (8)–(9) (PDF p. 4): spurious $d/d\ln Q^2$ operator printed outside $\int_0^1 dx\,\Delta G(x, Q^2) = 0$.
3. `arXiv:1012.4408` Table 2 caption (PDF p. 13): minor typo printing `0.7 and 0.1` instead of `0.7 and 1` (body rows correctly list `0.7` and `1`).
4. `arXiv:2309.12793` Sec. 3.1 & App. D: published NLO+NLL$_x^{\mathrm{PDF}}$ (NNPDF3.1sx+LHCb, POWHEG+Pythia 8) FASER$\nu$ $200\text{ fb}^{-1}$ yields ($439\,\nu_e$, $426\,\nu_\mu$, $25\,\nu_\tau$; $B$-meson adds $2.54\,\nu_e$, $0.79\,\nu_\tau$).
5. `arXiv:2306.01578` Sec. 5.3: published KS/NLO yields with Pythia 8 QCD-inspired CR (FASER$\nu$ $150\text{ fb}^{-1}$ $\sim 4000\,\nu_e$, $\sim 120\,\nu_\tau$; FLArE $3\text{ ab}^{-1}$ $\sim 1.4 \times 10^5\,\nu_e$, $\sim 6000\,\nu_\tau$).
6. FASER Run 3 experimental papers (`arXiv:2412.03186`, `2507.06022`, `2507.23552`, `2604.16244`) quoted above.
7. `arXiv:2211.11084` (Snowmass 2021 EF Report): poses the small-$x$ predictive QCD problem down to $x \sim 10^{-7}$.

---

## 9. Limitations and Open Parts

1. **LO collinear PDF and constant $K$-factor proxy:** The collinear baseline uses `arXiv:2312.12993` Table VII LO Param 2 PDFs with constant $K_{\mathrm{NLO}} = 2.5$ rather than full NLO/NNLO POWHEG/FONLL matrix elements with NNPDF3.1sx+LHCb PDFs.
2. **Linear `rcBFKL` matching breakdown:** As demonstrated quantitatively in Section 6.1, un-unitarized linear evolution cannot be consistently additively matched via $\mathcal{F}_{\mathrm{dip}}$ without unitarization or an alternative momentum-space subtraction scheme.
3. **GLR-MQ positivity clamp:** At $R = 0.4\text{ GeV}^{-1}$, uncompensated $-G^2$ drives $xG$ negative unless clamped; the momentum-conserving Zhu–Ruan evolution does not require clamping.
4. **Simplified forward hadronization & detector response:** Collinear Peterson/delta fragmentation with fixed $p_{T,H} = p_{T,c}$ omits color reconnection, intrinsic charm, and full detector reconstruction efficiencies/backgrounds (notably relevant to the $5.5\sigma$ `2604.16244` and `2306.01578` vs. `2309.12793` spread).
5. **1-loop running coupling and LO BK kernel:** Full NLL BK (collinearly improved / NLO impact factor) and nuclear Woods–Saxon impact-parameter geometry are deferred beyond this partial result.

---

## 10. References (All Opened and Inspected)

- `arXiv:2211.11084` — Snowmass 2021 Energy Frontier Report (posed).
- `arXiv:2312.12993` — P. Duwentäster, V. Guzey, I. Helenius, H. Paukkunen, *Proton PDFs with non-linear corrections from gluon recombination*, Phys. Rev. D 109, 094004 (2024) (progress).
- `arXiv:1012.4408` — J. L. Albacete, N. Armesto, J. G. Milhano, P. Quiroga-Arias, C. A. Salgado, Eur. Phys. J. C 71, 1705 (2011).
- `hep-ph/0310357` — S. Munier, R. Peschanski, *Traveling wave fronts and the transition to saturation*, Phys. Rev. D 69, 034008 (2004).
- `hep-ph/0609105` — I. Balitsky, Phys. Rev. D 75, 014001 (2007).
- `hep-ph/9907330` — W. Zhu, J. Ruan, Nucl. Phys. B 559, 378 (1999).
- `hep-ph/9809391` — W. Zhu, Nucl. Phys. B 551, 245 (1999).
- `hep-ph/0102025` — J. Blümlein et al., Phys. Lett. B 504, 235 (2001).
- `hep-ph/0406213` — W. Zhu, Z. Shen, *Properties of the gluon recombination functions* (2004).
- `hep-ph/0101199` — R. D. Ball, R. K. Ellis, *Heavy quark production at high energy*, JHEP 05 (2001) 053.
- `arXiv:2211.10142` — F. Silvetti, M. Bonvini, *Differential heavy quark pair production at small $x$* (2022).
- `arXiv:2211.14094` — J. Rausch, V. Guzey, M. Klasen, Phys. Rev. D 107, 054003 (2023).
- `arXiv:1308.1258` — H. Fujii, K. Watanabe (2013).
- `arXiv:2210.08890` — R. Maciuła, A. Szczurek, Phys. Rev. D 107, 034002 (2023).
- `arXiv:2306.01578` — A. Bhattacharya, F. Kling, I. Sarcevic, A. M. Stasto, *Forward Neutrinos from Charm at Large Hadron Collider*, Phys. Rev. D 109, 014040 (2024).
- `arXiv:2309.12793` — L. Buonocore, F. Kling, L. Rottoli, J. Sominka, *Predictions for Neutrinos and New Physics from Forward Heavy Hadron Production at the LHC*, Eur. Phys. J. C 84 (2024).
- `arXiv:2403.12520` — FASER Collaboration, emulsion $\nu_e/\nu_\mu$ observation (2024).
- `arXiv:2412.03186` — FASER Collaboration, $65.6\text{ fb}^{-1}$ $\nu_\mu$ flux measurement (2024).
- `arXiv:2507.06022` — NN$\nu$flux, forward neutrino fluxes (2025).
- `arXiv:2507.23552` — K. Ohashi (FASER Collaboration), *Latest neutrino results from the FASER experiment and their implications for forward hadron production*, ICRC 2025.
- `arXiv:2604.16244` — FASER Collaboration, *Latest Results from the FASER Experiment*, Moriond 2026.
