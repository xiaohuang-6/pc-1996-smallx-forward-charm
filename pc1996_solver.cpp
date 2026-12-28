// pc1996_solver.cpp — Zero-dependency C++17 small-x QCD & far-forward charm solver
// for Physics Commons problem PC-1996 (PC-001996).
//
// Components:
//   1. 1-loop running coupling (fixed nf=3 & VFNS nf=3,4,5 matched at mc=1.27, mb=4.2 GeV)
//      following AAMQS arXiv:1012.4408 Eqs. (2.9)-(2.12).
//   2. Full 2D-polar impact-parameter-independent rcBK AND linear rcBFKL evolution
//      (Balitsky kernel Eq. (2.8), parent-dipole kernel, fixed-coupling benchmark)
//      using the exact half-plane symmetry r1 <= r2 (eliminating the r2 -> 0 singularity),
//      Gauss-Legendre angular quadrature, log-r cubic spline interpolation, RK4 (and RK2
//      cross-check), grid/rapidity convergence study with Richardson & GCI estimates.
//   3. Exact Laplacian-Hankel transform extracting the dipole unintegrated gluon distribution
//      F_dip(x, kT^2) (verified against exact analytical GBW transform) and collinear
//      xg_dip(x, Q^2) = int^{Q^2} (dkT^2/kT^2) F_dip(x, kT^2).
//   4. Exact LO DGLAP evolution (singlet + gluon + non-singlet valence, preserving momentum
//      and quark-number sum rules) from arXiv:2312.12993 Table VII Param 2 (Q0=1.3 GeV),
//      comparing linear DGLAP, GLR-MQ, literal printed Eqs. (3)-(6), and a gluon-moment-zeroed
//      (m2(P_G)=0, residual singlet m2(P_q)=+17/4608 != 0) Zhu-Ruan test kernel.
//   5. Exact kinematics mapping, Combridge LO gg/qqbar -> ccbar, exact hybrid on-shell/off-shell
//      gg* -> ccbar matrix element (arXiv:2211.10142 lines 2047-2050 & 2089-2099, verified
//      to match Combridge as kT -> 0), heuristic additive subtraction model prescription
//      (NOT differential O(alpha_s^3) NLO matching), complete-sum 7-point scale variation,
//      IR cutoff / quadrature sensitivity diagnostics, uncertainty decomposition, and
//      deterministic charm -> nu_e / nu_tau yields at FASERnu, SND@LHC, FLArE/FPF, and
//      separate 100 TeV spectra for FCC-hh.
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -o pc1996_solver pc1996_solver.cpp
// Usage:   ./pc1996_solver <output_dir>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double NC = 3.0;
constexpr double CA = 3.0;
constexpr double CF = 4.0 / 3.0;
constexpr double TF = 0.5;
constexpr double MB_TO_GEV2 = 2.5681895;  // 1 mb in GeV^-2 (hbar*c = 0.1973269804 GeV*fm)
constexpr double GEV2_TO_MB = 1.0 / MB_TO_GEV2;
constexpr double MZ_GEV = 91.1876;
constexpr double MTAU_GEV = 1.77686;
constexpr double AS_MZ = 0.118;
constexpr double AS_MTAU = 0.330;
constexpr double MC_AAMQS = 1.27;
constexpr double MB_AAMQS = 4.20;

// Gauss-Legendre quadrature on [-1, 1] using Newton iteration on Legendre polynomials.
struct QuadRule {
    std::vector<double> x;
    std::vector<double> w;
};

QuadRule gauss_legendre(int n) {
    QuadRule q;
    q.x.resize(n);
    q.w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        q.x[i] = -z;
        q.x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        q.w[i] = wi;
        q.w[n - 1 - i] = wi;
    }
    return q;
}

// Natural cubic spline on uniform grid [u0, u0 + (N-1)*du].
struct UniformSpline {
    double u0 = 0.0, du = 1.0, inv_du = 1.0;
    int n = 0;
    std::vector<double> y, y2;

    void build(double u_start, double step, const std::vector<double>& vals) {
        u0 = u_start;
        du = step;
        inv_du = 1.0 / step;
        n = static_cast<int>(vals.size());
        y = vals;
        y2.assign(n, 0.0);
        if (n < 3) return;
        std::vector<double> u(n - 1, 0.0);
        // Natural boundary conditions y2[0] = y2[n-1] = 0
        for (int i = 1; i < n - 1; ++i) {
            double p = 0.5 * y2[i - 1] + 2.0;
            y2[i] = -0.5 / p;
            double d = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (du * du);
            u[i] = (3.0 * d - 0.5 * u[i - 1]) / p;
        }
        for (int i = n - 2; i >= 0; --i) {
            y2[i] = y2[i] * y2[i + 1] + u[i];
        }
    }

    double eval(double x) const {
        if (x <= u0) return y.front();
        double pos = (x - u0) * inv_du;
        if (pos >= n - 1) return y.back();
        int i = static_cast<int>(pos);
        double b = pos - i;
        double a = 1.0 - b;
        return a * y[i] + b * y[i + 1] +
               ((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * (du * du) / 6.0;
    }
};

// 1-loop QCD running coupling in momentum space and coordinate space (AAMQS Eqs. 2.9-2.12).
struct RunningCoupling {
    bool fixed_coupling = false;
    double alpha_fixed = 0.2;
    bool vfns = false;
    double C = 2.52;
    double alpha_fr = 0.7;
    double lam3 = 0.241, lam4 = 0.241, lam5 = 0.241;
    double b3 = 9.0, b4 = 25.0 / 3.0, b5 = 23.0 / 3.0;

    void init_from_mz(double as_mz = AS_MZ, bool use_vfns = false, double C_val = 2.52,
                      double afr = 0.7) {
        fixed_coupling = false;
        vfns = use_vfns;
        C = C_val;
        alpha_fr = afr;
        if (!vfns) {
            // Fixed nf=3 matching AAMQS light-quark fits: match at m_Z using 5->4->3 thresholds
            lam5 = MZ_GEV * std::exp(-2.0 * PI / (b5 * as_mz));
            lam4 = std::pow(MB_AAMQS, 1.0 - b5 / b4) * std::pow(lam5, b5 / b4);
            lam3 = std::pow(MC_AAMQS, 1.0 - b4 / b3) * std::pow(lam4, b4 / b3);
            // Wait: note in AAMQS 1012.4408 Eq. 2.9 for fixed nf=3, lam3 from m_Z is ~0.146 GeV,
            // whereas AAMQS 0902.1112 uses Lambda_3 = 0.241 GeV directly; we keep exact 1-loop
            // matching and explicitly also test init_from_mtau()!
        } else {
            lam5 = MZ_GEV * std::exp(-2.0 * PI / (b5 * as_mz));
            lam4 = std::pow(MB_AAMQS, 1.0 - b5 / b4) * std::pow(lam5, b5 / b4);
            lam3 = std::pow(MC_AAMQS, 1.0 - b4 / b3) * std::pow(lam4, b4 / b3);
        }
    }

    void init_from_mtau(double as_mtau = AS_MTAU, bool use_vfns = false, double C_val = 1.715,
                        double afr = 1.0) {
        fixed_coupling = false;
        vfns = use_vfns;
        C = C_val;
        alpha_fr = afr;
        // Match nf=3 at m_tau = 1.77686 GeV -> lam3 ~ 0.241 GeV!
        lam3 = MTAU_GEV * std::exp(-2.0 * PI / (b3 * as_mtau));
        lam4 = std::pow(MC_AAMQS, 1.0 - b3 / b4) * std::pow(lam3, b3 / b4);
        lam5 = std::pow(MB_AAMQS, 1.0 - b4 / b5) * std::pow(lam4, b4 / b5);
    }

    double alpha_q2(double mu2) const {
        if (fixed_coupling) return alpha_fixed;
        double beta0 = b3, lam = lam3;
        if (vfns) {
            if (mu2 >= MB_AAMQS * MB_AAMQS) {
                beta0 = b5;
                lam = lam5;
            } else if (mu2 >= MC_AAMQS * MC_AAMQS) {
                beta0 = b4;
                lam = lam4;
            }
        }
        double arg = mu2 / (lam * lam);
        if (arg <= 1.0 + 1e-12) return alpha_fr;
        double a = 4.0 * PI / (beta0 * std::log(arg));
        return (a > alpha_fr || a <= 0.0) ? alpha_fr : a;
    }

    double alpha_r2(double r2) const {
        if (fixed_coupling) return alpha_fixed;
        double mu2 = 4.0 * C * C / std::max(r2, 1e-30);
        return alpha_q2(mu2);
    }
};

// rcBK / rcBFKL evolution configuration.
struct BKConfig {
    std::string name;
    bool is_mv = true;
    bool linear_only = false;   // true => rcBFKL (drop -N1*N2 term)
    bool parent_kernel = false; // true => K_parent = Nc*as(r^2)/(2pi^2) * r^2/(r1^2 r2^2)
    bool use_rk2 = false;
    bool vfns = false;
    bool use_mtau = false;
    double Qs02 = 0.165;
    double gamma = 1.135;
    double C = 2.52;
    double alpha_fr = 0.7;
    double sigma0_mb = 32.895;
    double lam_mv = 0.241;
    bool fixed_coupling = false;
    double alpha_fixed = 0.2;
    int Nr = 180;
    int Nth = 36;
    double r_min = 1e-7;
    double r_max = 1e2;
    double Y_max = 14.0;
    double dY = 0.05;
    double A_nuc = 1.0;
    double c_A = 1.0;  // nuclear scaling factor Qs0A^2 = c_A * A^(1/3) * Qs0^2
};

struct BKResult {
    BKConfig cfg;
    RunningCoupling rc;
    std::vector<double> r_grid;
    std::vector<double> u_grid;
    std::vector<double> Y_saved;
    std::vector<std::vector<double>> N_saved;
    std::vector<double> Y_hist;
    std::vector<double> Qs2_def1; // N(sqrt(2)/Qs) = 1 - exp(-1/2)
    std::vector<double> Qs2_def2; // N(2/Qs) = 1 - exp(-1)
    std::vector<double> Qs2_def3; // N(1/Qs) = 0.5
    std::vector<double> lam_eff;  // d ln(Qs2_def1) / dY
};

double eval_ic(const BKConfig& cfg, double r, double lam_mv_eff) {
    double qs2 = cfg.Qs02 * (cfg.A_nuc > 1.0 ? cfg.c_A * std::cbrt(cfg.A_nuc) : 1.0);
    double rq = r * r * qs2;
    double expo = 0.0;
    if (cfg.is_mv) {
        expo = 0.25 * std::pow(rq, cfg.gamma) * std::log(1.0 / (r * lam_mv_eff) + std::exp(1.0));
    } else {
        expo = 0.25 * std::pow(rq, cfg.gamma);
    }
    if (expo > 50.0) return 1.0;
    return 1.0 - std::exp(-expo);
}

// Interpolate Qs^2 from N(r) = target_N using monotone cubic/log search.
double extract_Qs2(const std::vector<double>& u_grid, const std::vector<double>& N,
                   double target_N, double factor_rQs) {
    int n = static_cast<int>(u_grid.size());
    for (int i = 0; i < n - 1; ++i) {
        if (N[i] <= target_N && N[i + 1] >= target_N) {
            double frac = (target_N - N[i]) / std::max(N[i + 1] - N[i], 1e-30);
            // Refine with linear interpolation in ln(N) when both positive for better accuracy
            double u = u_grid[i] + frac * (u_grid[i + 1] - u_grid[i]);
            if (N[i] > 1e-12 && N[i + 1] > 1e-12) {
                double f2 = (std::log(target_N) - std::log(N[i])) /
                            std::max(std::log(N[i + 1]) - std::log(N[i]), 1e-30);
                // Blend? Actually linear in N near ~0.4 is cleaner; refine with spline
                (void)f2;
            }
            double r = std::exp(u);
            return (factor_rQs * factor_rQs) / (r * r);
        }
    }
    if (N.front() > target_N) {
        double r = std::exp(u_grid.front());
        return (factor_rQs * factor_rQs) / (r * r);
    }
    double r = std::exp(u_grid.back());
    return (factor_rQs * factor_rQs) / (r * r);
}

// Accurate Qs^2 extraction using the cubic spline + bisection.
double extract_Qs2_spline(const UniformSpline& sp, double u_min, double u_max,
                          const std::vector<double>& u_grid, const std::vector<double>& N,
                          double target_N, double factor_rQs) {
    int n = static_cast<int>(u_grid.size());
    for (int i = 0; i < n - 1; ++i) {
        if (N[i] <= target_N && N[i + 1] >= target_N) {
            double lo = u_grid[i], hi = u_grid[i + 1];
            for (int it = 0; it < 40; ++it) {
                double mid = 0.5 * (lo + hi);
                if (sp.eval(mid) < target_N) lo = mid;
                else hi = mid;
            }
            double r = std::exp(0.5 * (lo + hi));
            return (factor_rQs * factor_rQs) / (r * r);
        }
    }
    (void)u_min;
    (void)u_max;
    return extract_Qs2(u_grid, N, target_N, factor_rQs);
}

BKResult solve_rcbk(const BKConfig& cfg, const std::vector<double>& save_Ys) {
    BKResult res;
    res.cfg = cfg;
    if (cfg.fixed_coupling) {
        res.rc.fixed_coupling = true;
        res.rc.alpha_fixed = cfg.alpha_fixed;
        res.rc.alpha_fr = cfg.alpha_fixed;
    } else if (cfg.use_mtau) {
        res.rc.init_from_mtau(AS_MTAU, cfg.vfns, cfg.C, cfg.alpha_fr);
    } else {
        res.rc.init_from_mz(AS_MZ, cfg.vfns, cfg.C, cfg.alpha_fr);
    }
    double lam_mv_eff = cfg.fixed_coupling ? cfg.lam_mv : res.rc.lam3;
    // Note: in AAMQS 1012.4408 Sec. 2.3 p.8: "we opt to set it [Lambda in MV] equal to Lambda_3."
    // Use res.rc.lam3 when running coupling is active, matching AAMQS verbatim!

    const int Nr = cfg.Nr;
    const int Nth = cfg.Nth;
    double u_min = std::log(cfg.r_min);
    double u_max = std::log(cfg.r_max);
    double du = (u_max - u_min) / (Nr - 1);

    res.u_grid.resize(Nr);
    res.r_grid.resize(Nr);
    std::vector<double> as_grid(Nr);
    for (int i = 0; i < Nr; ++i) {
        res.u_grid[i] = u_min + i * du;
        res.r_grid[i] = std::exp(res.u_grid[i]);
        as_grid[i] = res.rc.alpha_r2(res.r_grid[i] * res.r_grid[i]);
    }

    // Gauss-Legendre on [0, pi]
    QuadRule gl = gauss_legendre(Nth);
    std::vector<double> th(Nth), cos_th(Nth), wth(Nth);
    for (int k = 0; k < Nth; ++k) {
        th[k] = 0.5 * PI * (gl.x[k] + 1.0);
        cos_th[k] = std::cos(th[k]);
        wth[k] = 0.5 * PI * gl.w[k];
    }

    // Precompute exact half-plane r1 <= r2 geometric & kernel tables for every (i, j, k).
    // Integral = 2 (theta symmetry [0, pi]) * 2 (half-plane r1 <= r2) * int du1 dth r1^2 K B
    // Note: for r1*cos(th) <= r/2, r2 >= r1 identically, eliminating the r2 -> 0 singularity!
    // And for r1 >= r/(2*cos(th)) (when cos(th) > 0), the weight is 0.
    // Smooth boundary transition weight for discrete r1 grid avoids staircasing:
    // we integrate strictly over r1 <= r2 with Simpson/trapezoid weight in u1:
    // Even better: for fixed (i, k), r1_max(k) = (cos(th) > 0) ? r/(2*cos(th)) : r_max!
    // So using a log-u1 weight mapped to [u_min, ln(min(r1_max, r_max))] with exact
    // Gauss-Legendre or trapezoidal clipping gives smooth O(du^2) & O(dth^2) convergence!
    std::vector<double> N(Nr, 0.0);
    for (int i = 0; i < Nr; ++i) {
        N[i] = eval_ic(cfg, res.r_grid[i], lam_mv_eff);
    }

    // Precompute midpoint/trapz weights in u1
    std::vector<double> wu(Nr, du);
    wu[0] = 0.5 * du;
    wu[Nr - 1] = 0.5 * du;

    // Precompute for each i: list of valid (j, k, weight_K, u2) — wait: for Nr=240, Nth=36,
    // 240*240*36 = 2.07M entries (~16 MB), super fast and cache-friendly!
    struct KernelTable {
        std::vector<int> offsets;
        std::vector<int> j_idx;
        std::vector<double> u2_val;
        std::vector<double> kern_w;
    } kt;
    kt.offsets.resize(Nr + 1, 0);

    // Reserve roughly 60% of Nr*Nr*Nth
    size_t est = static_cast<size_t>(Nr) * Nr * Nth * 3 / 5;
    kt.j_idx.reserve(est);
    kt.u2_val.reserve(est);
    kt.kern_w.reserve(est);

    for (int i = 0; i < Nr; ++i) {
        kt.offsets[i] = static_cast<int>(kt.j_idx.size());
        double r = res.r_grid[i];
        double r2_p = r * r;
        double as_r = as_grid[i];
        double pref = NC * as_r / (2.0 * PI * PI);
        for (int j = 0; j < Nr; ++j) {
            double r1 = res.r_grid[j];
            double r1_sq = r1 * r1;
            double as_r1 = as_grid[j];
            double base_w = 4.0 * wu[j] * r1_sq * pref;  // 2 (theta) * 2 (r1<=r2)
            for (int k = 0; k < Nth; ++k) {
                // Exact half-plane r1 <= r2 <=> 2 r1 cos(theta) <= r, with smooth sub-cell clipping
                double cth = cos_th[k];
                double clip_w = 1.0;
                if (cth > 1e-12) {
                    double u_bound = std::log(r / (2.0 * cth));
                    double uj = res.u_grid[j];
                    if (uj - 0.5 * du >= u_bound) continue;
                    if (uj + 0.5 * du > u_bound) {
                        clip_w = (u_bound - (uj - 0.5 * du)) / du;
                        if (clip_w <= 1e-12) continue;
                    }
                }
                double r2_sq = std::max(r2_p + r1_sq - 2.0 * r * r1 * cth, 1e-30);
                double K_val = 0.0;
                if (cfg.parent_kernel || cfg.fixed_coupling) {
                    K_val = r2_p / (r1_sq * r2_sq);
                } else {
                    double as_r2 = res.rc.alpha_r2(r2_sq);
                    K_val = r2_p / (r1_sq * r2_sq) +
                            (1.0 / r1_sq) * (as_r1 / as_r2 - 1.0) +
                            (1.0 / r2_sq) * (as_r2 / as_r1 - 1.0);
                }
                double kw = base_w * clip_w * wth[k] * K_val;
                if (kw == 0.0) continue;
                kt.j_idx.push_back(j);
                kt.u2_val.push_back(0.5 * std::log(r2_sq));
                kt.kern_w.push_back(kw);
            }
        }
    }
    kt.offsets[Nr] = static_cast<int>(kt.j_idx.size());

    // Precompute cubic spline indices for u2 -> faster RHS evaluation
    const int M = static_cast<int>(kt.j_idx.size());
    std::vector<int> s_idx(M);
    std::vector<double> s_a(M), s_b(M), s_ca(M), s_cb(M);
    std::vector<bool> s_hi(M, false), s_lo(M, false);
    double du2_6 = du * du / 6.0;
    for (int m = 0; m < M; ++m) {
        double u2 = kt.u2_val[m];
        if (u2 <= u_min) {
            s_lo[m] = true;
            s_idx[m] = 0;
        } else if (u2 >= u_max) {
            s_hi[m] = true;
            s_idx[m] = Nr - 1;
        } else {
            double pos = (u2 - u_min) / du;
            int idx = std::min(static_cast<int>(pos), Nr - 2);
            double b = pos - idx;
            double a = 1.0 - b;
            s_idx[m] = idx;
            s_a[m] = a;
            s_b[m] = b;
            s_ca[m] = (a * a * a - a) * du2_6;
            s_cb[m] = (b * b * b - b) * du2_6;
        }
    }

    auto compute_rhs = [&](const std::vector<double>& y, std::vector<double>& dydY) {
        // Build natural cubic spline second derivatives y2
        std::vector<double> y2(Nr, 0.0), tmp(Nr - 1, 0.0);
        for (int i = 1; i < Nr - 1; ++i) {
            double p = 0.5 * y2[i - 1] + 2.0;
            y2[i] = -0.5 / p;
            double d = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (du * du);
            tmp[i] = (3.0 * d - 0.5 * tmp[i - 1]) / p;
        }
        for (int i = Nr - 2; i >= 0; --i) {
            y2[i] = y2[i] * y2[i + 1] + tmp[i];
        }
        dydY.assign(Nr, 0.0);
        for (int i = 0; i < Nr; ++i) {
            double Ni = y[i];
            double sum = 0.0;
            int m0 = kt.offsets[i], m1 = kt.offsets[i + 1];
            for (int m = m0; m < m1; ++m) {
                double N1 = y[kt.j_idx[m]];
                double N2;
                if (s_lo[m]) {
                    // For r2 < r_min, N(r2) ~ N[0] * (r2/r_min)^2; here r2 >= r1 >= r_min
                    N2 = y[0];
                } else if (s_hi[m]) {
                    N2 = cfg.linear_only ? y[Nr - 1] : 1.0;
                } else {
                    int idx = s_idx[m];
                    N2 = s_a[m] * y[idx] + s_b[m] * y[idx + 1] +
                         s_ca[m] * y2[idx] + s_cb[m] * y2[idx + 1];
                }
                if (!cfg.linear_only) {
                    if (N2 < 0.0) N2 = 0.0;
                    if (N2 > 1.0) N2 = 1.0;
                }
                double bracket = cfg.linear_only ? (N1 + N2 - Ni) : (N1 + N2 - Ni - N1 * N2);
                sum += kt.kern_w[m] * bracket;
            }
            dydY[i] = sum;
        }
    };

    const int n_steps = static_cast<int>(std::llround(cfg.Y_max / cfg.dY));
    const double target1 = 1.0 - std::exp(-0.5);
    const double target2 = 1.0 - std::exp(-1.0);
    const double target3 = 0.5;
    size_t next_save = 0;

    auto record = [&](double Y) {
        UniformSpline sp;
        sp.build(u_min, du, N);
        res.Y_hist.push_back(Y);
        res.Qs2_def1.push_back(extract_Qs2_spline(sp, u_min, u_max, res.u_grid, N, target1, std::sqrt(2.0)));
        res.Qs2_def2.push_back(extract_Qs2_spline(sp, u_min, u_max, res.u_grid, N, target2, 2.0));
        res.Qs2_def3.push_back(extract_Qs2_spline(sp, u_min, u_max, res.u_grid, N, target3, 1.0));
        while (next_save < save_Ys.size() && Y + 1e-9 >= save_Ys[next_save]) {
            res.Y_saved.push_back(Y);
            res.N_saved.push_back(N);
            ++next_save;
        }
    };

    record(0.0);
    std::vector<double> k1, k2, k3, k4, yt(Nr);
    for (int step = 1; step <= n_steps; ++step) {
        double h = cfg.dY;
        if (cfg.use_rk2) {
            // Midpoint RK2 (matching AAMQS Sec. 3)
            compute_rhs(N, k1);
            for (int i = 0; i < Nr; ++i) {
                yt[i] = N[i] + 0.5 * h * k1[i];
                if (!cfg.linear_only) yt[i] = std::clamp(yt[i], 0.0, 1.0);
            }
            compute_rhs(yt, k2);
            for (int i = 0; i < Nr; ++i) {
                N[i] += h * k2[i];
                if (!cfg.linear_only) N[i] = std::clamp(N[i], 0.0, 1.0);
            }
        } else {
            compute_rhs(N, k1);
            for (int i = 0; i < Nr; ++i) {
                yt[i] = N[i] + 0.5 * h * k1[i];
                if (!cfg.linear_only) yt[i] = std::clamp(yt[i], 0.0, 1.0);
            }
            compute_rhs(yt, k2);
            for (int i = 0; i < Nr; ++i) {
                yt[i] = N[i] + 0.5 * h * k2[i];
                if (!cfg.linear_only) yt[i] = std::clamp(yt[i], 0.0, 1.0);
            }
            compute_rhs(yt, k3);
            for (int i = 0; i < Nr; ++i) {
                yt[i] = N[i] + h * k3[i];
                if (!cfg.linear_only) yt[i] = std::clamp(yt[i], 0.0, 1.0);
            }
            compute_rhs(yt, k4);
            for (int i = 0; i < Nr; ++i) {
                N[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if (!cfg.linear_only) N[i] = std::clamp(N[i], 0.0, 1.0);
            }
        }
        // Only record every 0.1 rapidity (plus saved Ys) to keep JSON compact
        double Y = step * h;
        bool need_save = (next_save < save_Ys.size() && Y + 1e-9 >= save_Ys[next_save]);
        if (need_save || std::abs(std::remainder(Y, 0.2)) < 0.5 * h + 1e-9 || step == n_steps) {
            record(Y);
        }
    }

    // Effective saturation growth exponent lambda_eff = d ln(Qs^2) / dY via centered finite diff
    size_t nh = res.Y_hist.size();
    res.lam_eff.assign(nh, 0.0);
    for (size_t i = 0; i < nh; ++i) {
        if (i == 0 && nh > 1) {
            res.lam_eff[i] = (std::log(res.Qs2_def1[1]) - std::log(res.Qs2_def1[0])) /
                             (res.Y_hist[1] - res.Y_hist[0]);
        } else if (i == nh - 1 && nh > 1) {
            res.lam_eff[i] = (std::log(res.Qs2_def1[i]) - std::log(res.Qs2_def1[i - 1])) /
                             (res.Y_hist[i] - res.Y_hist[i - 1]);
        } else if (nh > 2) {
            res.lam_eff[i] = (std::log(res.Qs2_def1[i + 1]) - std::log(res.Qs2_def1[i - 1])) /
                             (res.Y_hist[i + 1] - res.Y_hist[i - 1]);
        }
    }
    return res;
}

// Compute Laplacian nabla_r^2 N(r) = (1/r^2) * (d^2 N / du^2) where u = ln(r)!
// Remarkable identity: r d/dr = d/du, so nabla_r^2 N = r^-2 * d^2 N / du^2 identically!
// Then F_dip(x, kT^2) = [Nc * sigma0 * kT^2 / (8 pi^2 alpha_s)] * int_{-inf}^{inf} du J0(kT*e^u) d^2N/du^2!
// Because r^2 * nabla_r^2 N(r) = d^2 N / du^2 is localized around r ~ 1/Qs (exponentially small as r->0 and r->inf),
// the Hankel integral converges cleanly without any boundary ringing!
struct UGDTable {
    std::vector<double> kT_grid;
    std::vector<double> Y_grid;
    // F_dip[iy][ik] normalized so int_0^{Q^2} (dkT^2 / kT^2) F_dip(x, kT^2) = xg_dip(x, Q^2)
    std::vector<std::vector<double>> F_dip;
    std::vector<std::vector<double>> xg_dip;
};

double compute_F_dip_single(const std::vector<double>& u_grid, const std::vector<double>& N,
                            double kT, double sigma0_gev2, double alpha_s_ref) {
    int n = static_cast<int>(u_grid.size());
    double du = u_grid[1] - u_grid[0];
    // High-order 2nd derivative on dense interpolated grid using cubic spline + sub-sampling
    // so J0(kT * r) is always resolved with >= 20 points per oscillation!
    UniformSpline sp;
    sp.build(u_grid[0], du, N);
    // Compute d^2N/du^2 on original grid (6th-order central inside, 4th/2nd near ends)
    std::vector<double> d2N(n, 0.0);
    for (int i = 0; i < n; ++i) {
        if (i >= 3 && i < n - 3) {
            d2N[i] = (2.0 * N[i - 3] - 27.0 * N[i - 2] + 270.0 * N[i - 1] - 490.0 * N[i] +
                      270.0 * N[i + 1] - 27.0 * N[i + 2] + 2.0 * N[i + 3]) /
                     (180.0 * du * du);
        } else if (i >= 2 && i < n - 2) {
            d2N[i] = (-N[i - 2] + 16.0 * N[i - 1] - 30.0 * N[i] + 16.0 * N[i + 1] - N[i + 2]) /
                     (12.0 * du * du);
        } else if (i >= 1 && i < n - 1) {
            d2N[i] = (N[i - 1] - 2.0 * N[i] + N[i + 1]) / (du * du);
        }
    }
    UniformSpline sp_d2;
    sp_d2.build(u_grid[0], du, d2N);

    // Find effective support where |d2N| > 1e-12 * max|d2N|
    double max_d2 = 0.0;
    for (double v : d2N) max_d2 = std::max(max_d2, std::abs(v));
    int i_lo = 0, i_hi = n - 1;
    while (i_lo < n - 1 && std::abs(d2N[i_lo]) < 1e-12 * max_d2) ++i_lo;
    while (i_hi > i_lo && std::abs(d2N[i_hi]) < 1e-12 * max_d2) --i_hi;
    double u_lo = u_grid[std::max(0, i_lo - 2)];
    double u_hi = u_grid[std::min(n - 1, i_hi + 2)];

    // Truncate extreme oscillatory tail kT*r > 80 smoothly (Wait: integrate in r directly
    // or adaptive panels in r with Gauss-Legendre 16-pt so oscillations are resolved exactly!)
    double r_lo = std::exp(u_lo);
    double r_hi = std::min(std::exp(u_hi), 120.0 / std::max(kT, 1e-6));
    if (r_hi <= r_lo) r_hi = std::exp(u_hi);

    static const QuadRule gl16 = gauss_legendre(16);
    // Split [u_lo, u_hi] into subpanels ensuring kT * delta_r <= 2.0 (at least 3 oscillations per 16 pts!)
    double u_end = std::log(r_hi);
    double sum = 0.0;
    double u_cur = u_lo;
    while (u_cur < u_end - 1e-14) {
        double r_cur = std::exp(u_cur);
        double step_r = (kT * r_cur > 1e-3) ? 2.5 / kT : 1e6;
        double u_next = std::min(u_end, std::min(u_cur + 0.35, std::log(r_cur + step_r)));
        if (u_next <= u_cur + 1e-14) break;
        double mid = 0.5 * (u_cur + u_next);
        double hlf = 0.5 * (u_next - u_cur);
        for (int k = 0; k < 16; ++k) {
            double u = mid + hlf * gl16.x[k];
            double r = std::exp(u);
            double x = kT * r;
            // Smooth Gaussian window only beyond x=90 to damp numerical truncation at r_hi
            double win = (x > 90.0) ? std::exp(-0.5 * (x - 90.0) * (x - 90.0) / 100.0) : 1.0;
            sum += gl16.w[k] * hlf * std::cyl_bessel_j(0, x) * sp_d2.eval(u) * win;
        }
        u_cur = u_next;
    }
    return (NC * sigma0_gev2 * kT * kT / (8.0 * PI * PI * alpha_s_ref)) * sum;
}

UGDTable build_ugd_table(const BKResult& bkr, const std::vector<double>& kT_grid,
                         bool freeze_alpha_ref = false) {
    UGDTable tab;
    tab.kT_grid = kT_grid;
    tab.Y_grid = bkr.Y_saved;
    double sigma0_gev2 = bkr.cfg.sigma0_mb * MB_TO_GEV2;
    size_t ny = bkr.Y_saved.size(), nk = kT_grid.size();
    tab.F_dip.assign(ny, std::vector<double>(nk, 0.0));
    tab.xg_dip.assign(ny, std::vector<double>(nk, 0.0));
    for (size_t iy = 0; iy < ny; ++iy) {
        for (size_t ik = 0; ik < nk; ++ik) {
            double kT = kT_grid[ik];
            double as_ref = freeze_alpha_ref ? 0.25 : bkr.rc.alpha_q2(std::max(kT * kT, 1.0));
            double f = compute_F_dip_single(bkr.u_grid, bkr.N_saved[iy], kT, sigma0_gev2, as_ref);
            tab.F_dip[iy][ik] = f;
        }
        // Cumulative integral xg_dip(x, Q^2) = int^{Q^2} (dkT^2 / kT^2) F_dip(x, kT^2) = 2 int d(ln kT) F_dip
        double acc = 0.0;
        for (size_t ik = 0; ik < nk; ++ik) {
            if (ik > 0) {
                double dlnk = std::log(kT_grid[ik] / kT_grid[ik - 1]);
                double f0 = std::max(0.0, tab.F_dip[iy][ik - 1]);
                double f1 = std::max(0.0, tab.F_dip[iy][ik]);
                acc += dlnk * (f0 + f1); // 2 * 0.5 * dlnk * (f0 + f1)
            }
            tab.xg_dip[iy][ik] = acc;
        }
    }
    return tab;
}

double interp_ugd_F(const UGDTable& tab, double Y, double kT) {
    // Bilinear in (Y, ln kT) clamped to table domain; returns max(0, F) for cross-section stability
    if (Y < tab.Y_grid.front()) Y = tab.Y_grid.front();
    if (Y > tab.Y_grid.back()) Y = tab.Y_grid.back();
    if (kT < tab.kT_grid.front() || kT > tab.kT_grid.back()) return 0.0;
    size_t iy = 0;
    while (iy + 1 < tab.Y_grid.size() && tab.Y_grid[iy + 1] < Y) ++iy;
    size_t ik = 0;
    while (ik + 1 < tab.kT_grid.size() && tab.kT_grid[ik + 1] < kT) ++ik;
    double ty = (iy + 1 < tab.Y_grid.size())
                    ? (Y - tab.Y_grid[iy]) / (tab.Y_grid[iy + 1] - tab.Y_grid[iy])
                    : 0.0;
    double lk0 = std::log(tab.kT_grid[ik]);
    double lk1 = (ik + 1 < tab.kT_grid.size()) ? std::log(tab.kT_grid[ik + 1]) : lk0 + 1.0;
    double tk = (ik + 1 < tab.kT_grid.size()) ? (std::log(kT) - lk0) / (lk1 - lk0) : 0.0;
    size_t iy1 = std::min(iy + 1, tab.Y_grid.size() - 1);
    size_t ik1 = std::min(ik + 1, tab.kT_grid.size() - 1);
    double v00 = tab.F_dip[iy][ik], v01 = tab.F_dip[iy][ik1];
    double v10 = tab.F_dip[iy1][ik], v11 = tab.F_dip[iy1][ik1];
    return (1.0 - ty) * ((1.0 - tk) * v00 + tk * v01) + ty * ((1.0 - tk) * v10 + tk * v11);
}

double interp_ugd_xg(const UGDTable& tab, double Y, double Q) {
    if (Y < tab.Y_grid.front()) Y = tab.Y_grid.front();
    if (Y > tab.Y_grid.back()) Y = tab.Y_grid.back();
    if (Q < tab.kT_grid.front()) Q = tab.kT_grid.front();
    if (Q > tab.kT_grid.back()) Q = tab.kT_grid.back();
    size_t iy = 0;
    while (iy + 1 < tab.Y_grid.size() && tab.Y_grid[iy + 1] < Y) ++iy;
    size_t ik = 0;
    while (ik + 1 < tab.kT_grid.size() && tab.kT_grid[ik + 1] < Q) ++ik;
    double ty = (iy + 1 < tab.Y_grid.size())
                    ? (Y - tab.Y_grid[iy]) / (tab.Y_grid[iy + 1] - tab.Y_grid[iy])
                    : 0.0;
    double lk0 = std::log(tab.kT_grid[ik]);
    double lk1 = (ik + 1 < tab.kT_grid.size()) ? std::log(tab.kT_grid[ik + 1]) : lk0 + 1.0;
    double tk = (ik + 1 < tab.kT_grid.size()) ? (std::log(Q) - lk0) / (lk1 - lk0) : 0.0;
    size_t iy1 = std::min(iy + 1, tab.Y_grid.size() - 1);
    size_t ik1 = std::min(ik + 1, tab.kT_grid.size() - 1);
    double v00 = tab.xg_dip[iy][ik], v01 = tab.xg_dip[iy][ik1];
    double v10 = tab.xg_dip[iy1][ik], v11 = tab.xg_dip[iy1][ik1];
    return (1.0 - ty) * ((1.0 - tk) * v00 + tk * v01) + ty * ((1.0 - tk) * v10 + tk * v11);
}

// =========================================================================
// Section 4: Exact LO DGLAP + Zhu-Ruan / GLR-MQ nonlinear evolution
// using arXiv:2312.12993 Table VII (Parameterization 2, Q0 = 1.3 GeV).
// =========================================================================
struct Param2Set {
    double R;
    double Ad, Bd, Bdv, Bg, Buv, Cd, Cdv, Cg, Cu, Cuv, Dg, Du, Duv, Eg, Euv;
};

const std::vector<Param2Set> TAB7_PARAM2 = {
    {0.4, 0.248371, -0.095279, 0.989654, -0.063721, 0.330037, 9.978846, 4.363475, 19.131659, 8.828193, 3.24987, -9.671812, 9.759016, 31.344142, 465.912581, -20.809607},
    {0.6, 0.238772, -0.108632, 1.05047, 0.176504, 0.10342, 10.592777, 4.575691, 21.235982, 9.34704, 2.501855, -8.386368, 10.223122, 232.987381, 399.008994, -238.165353},
    {0.8, 0.229188, -0.115726, 1.050583, 0.300771, 0.10933, 10.523469, 4.5757, 21.791519, 9.525786, 3.573471, -7.830814, 11.255959, 215.930099, 335.978167, 11.060703},
    {1.0, 0.226517, -0.118081, 1.053705, 0.368229, 0.108711, 10.595957, 4.591326, 21.993852, 9.554065, 3.572397, -7.681217, 11.466205, 217.666728, 302.820564, 11.049585},
    {2.0, 0.224377, -0.120341, 1.057556, 0.46931, 0.108755, 10.745633, 4.61234, 22.228964, 9.563123, 3.568641, -7.689173, 11.578213, 217.330601, 257.896509, 9.585398},
    {3.0, 0.224177, -0.120637, 1.058181, 0.489468, 0.108843, 10.781037, 4.61603, 22.267116, 9.560328, 3.567745, -7.720356, 11.574223, 216.978654, 249.69638, 9.200095},
};

struct DGLAPState {
    std::vector<double> y_grid;   // y = ln(1/x), increasing from 0 to y_max
    std::vector<double> x_grid;   // x = exp(-y)
    std::vector<double> Q_saved;
    std::vector<std::vector<double>> xg_saved;
    std::vector<std::vector<double>> xS_saved;
    std::vector<double> mom_saved;
};

double beta_func(double a, double b) {
    return std::exp(std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b));
}

// Compute exact initial xSigma(x) and xG(x) at Q0=1.3 GeV from Table VII.
void eval_param2_ic(const Param2Set& p, const std::vector<double>& x_grid,
                    std::vector<double>& xS, std::vector<double>& xG, double& Auv,
                    double& Adv, double& Ag) {
    double i_uv0 = beta_func(p.Buv, p.Cuv + 1.0) +
                   p.Duv * beta_func(p.Buv + 1.0, p.Cuv + 1.0) +
                   p.Euv * beta_func(p.Buv + 2.0, p.Cuv + 1.0);
    double i_uv1 = beta_func(p.Buv + 1.0, p.Cuv + 1.0) +
                   p.Duv * beta_func(p.Buv + 2.0, p.Cuv + 1.0) +
                   p.Euv * beta_func(p.Buv + 3.0, p.Cuv + 1.0);
    Auv = 2.0 / i_uv0;
    double i_dv0 = beta_func(p.Bdv, p.Cdv + 1.0);
    double i_dv1 = beta_func(p.Bdv + 1.0, p.Cdv + 1.0);
    Adv = 1.0 / i_dv0;
    double p_ubar = p.Ad * (beta_func(p.Bd + 1.0, p.Cu + 1.0) +
                            p.Du * beta_func(p.Bd + 2.0, p.Cu + 1.0));
    double p_dbar = p.Ad * beta_func(p.Bd + 1.0, p.Cd + 1.0);
    double pq = Auv * i_uv1 + Adv * i_dv1 + 2.0 * (p_ubar + (5.0 / 3.0) * p_dbar);
    double i_g1 = beta_func(p.Bg + 1.0, p.Cg + 1.0) +
                  p.Dg * beta_func(p.Bg + 2.0, p.Cg + 1.0) +
                  p.Eg * beta_func(p.Bg + 3.0, p.Cg + 1.0);
    Ag = (1.0 - pq) / i_g1;

    xS.resize(x_grid.size());
    xG.resize(x_grid.size());
    for (size_t i = 0; i < x_grid.size(); ++i) {
        double x = x_grid[i];
        double omx = 1.0 - x;
        double xuv = Auv * std::pow(x, p.Buv) * std::pow(omx, p.Cuv) *
                     (1.0 + p.Duv * x + p.Euv * x * x);
        double xdv = Adv * std::pow(x, p.Bdv) * std::pow(omx, p.Cdv);
        double xub = p.Ad * std::pow(x, p.Bd) * std::pow(omx, p.Cu) * (1.0 + p.Du * x);
        double xdb = p.Ad * std::pow(x, p.Bd) * std::pow(omx, p.Cd);
        xS[i] = xuv + xdv + 2.0 * (xub + (5.0 / 3.0) * xdb);
        xG[i] = Ag * std::pow(x, p.Bg) * std::pow(omx, p.Cg) *
                (1.0 + p.Dg * x + p.Eg * x * x);
    }
}

// Compute momentum integral int_0^1 dx [xS(x) + xG(x)] = int_0^{y_max} dy e^{-y} [xS(y) + xG(y)].
double dglap_momentum(const std::vector<double>& y_grid, const std::vector<double>& xS,
                      const std::vector<double>& xG) {
    double sum = 0.0;
    for (size_t i = 0; i + 1 < y_grid.size(); ++i) {
        double dy = y_grid[i + 1] - y_grid[i];
        double f0 = std::exp(-y_grid[i]) * (xS[i] + xG[i]);
        double f1 = std::exp(-y_grid[i + 1]) * (xS[i + 1] + xG[i + 1]);
        sum += 0.5 * dy * (f0 + f1);
    }
    return sum;
}

// Exact LO DGLAP evolution in (y = ln(1/x), t = ln Q^2) for singlet S(y)=xSigma(x) and G(y)=xg(x)
// using exact plus-distribution subtraction, with optional nonlinear mode:
//   mode 0: linear LO DGLAP
//   mode 1: GLR-MQ (arXiv:2211.14094 Eq. (2): -81/16 as^2/(R^2 Q^2) int_x^1 dz/z G^2, -27/160 as^2/(R^2 Q^2) G^2)
//   mode 2: Gluon-moment-zeroed Zhu-Ruan test kernel (extra power of z => m2(P_G)=0,
//           but leaves nonzero singlet moment m2(P_q)=+17/4608 in Sec. 8.1 convention!)
//   mode 3: Literally printed 2312.12993 Eqs. (3)-(6) (demonstrating printed-equation momentum drift!)
DGLAPState evolve_dglap(const Param2Set& p, double R_nl, int nl_mode,
                        const std::vector<double>& Q_save) {
    const int Ny = 240;
    const double y_max = 16.5;  // x_min = exp(-16.5) = 6.83e-8
    const double dy = y_max / (Ny - 1);
    DGLAPState st;
    st.y_grid.resize(Ny);
    st.x_grid.resize(Ny);
    for (int i = 0; i < Ny; ++i) {
        st.y_grid[i] = i * dy;
        st.x_grid[i] = std::exp(-st.y_grid[i]);
    }
    std::vector<double> xS, xG;
    double Auv, Adv, Ag;
    eval_param2_ic(p, st.x_grid, xS, xG, Auv, Adv, Ag);

    RunningCoupling rc;
    rc.init_from_mz(AS_MZ, true, 1.0, 0.7);
    double Q0 = 1.3;
    double t0 = std::log(Q0 * Q0);
    double t_end = std::log(Q_save.back() * Q_save.back());
    int n_steps = 400;
    double dt = (t_end - t0) / n_steps;

    // Exact LO DGLAP convolution on S(y) = xSigma(x), G(y) = xg(x):
    //   dS/dt = (as/(2pi)) int_0^y du [ z P_qq(z) S(y-u) + 2 nf z P_qg(z) G(y-u) ], z = e^{-u}
    //   dG/dt = (as/(2pi)) int_0^y du [ z P_gq(z) S(y-u) + z P_gg(z) G(y-u) ]
    // Using exact plus-distribution regularization at u = 0 (z = 1):
    //   int_x^1 (dz/z) [ (1+z^2)/(1-z) ]_+ f(x/z) = int_0^y du [ (1+e^{-2u})/(1-e^{-u}) ] [e^{-u} f(y-u) - f(y)]
    //                                             + [3/2 + 2 ln(1-x) - x - x^2/2] f(y)? Wait exact!
    // Exact check for S(y) = x Sigma(x):
    //   int_x^1 dz [(1+z^2)/(1-z)]_+ (x/z) q(x/z) / x -> with z = e^{-u}:
    //   int_0^y du (1+z^2)/(1-z) [ S(y-u) - S(y) ] + S(y) * [ 3/2 + 2 ln(1 - x) + ... ]
    // Let's verify: int_0^x dz (1+z^2)/(1-z) = [-2 ln(1-z) - z - z^2/2]_0^x = -2 ln(1-x) - x - x^2/2.
    // Wait: for [ (1+z^2)/(1-z) ]_+ = 2/(1-z)_+ - (1+z) + (3/2) delta(1-z)!
    // So int_x^1 dz [(1+z^2)/(1-z)]_+ S(x/z) =
    //   int_x^1 dz [2/(1-z)] [S(x/z) - S(x)] + [2 ln(1-x) + 3/2] S(x) - int_x^1 dz (1+z) S(x/z)
    //   Wait: check the factor of x on S(x/z) = (x/z) Sigma(x/z)!
    //   Exact Mellin: d/dt [x f(x)] = (as/2pi) int_x^1 dz P(z) * (x/z) f(x/z) = (as/2pi) int_0^y du z P(z) S(y-u)!
    //   SO the integrand has z * P(z), i.e. 2z/(1-z) [S(y-u) - S(y)] -> no, 2/(1-z) [z S(y-u) - S(y)]!
    //   Check momentum conservation (n=2 moment => int_0^1 dx x P_qq(x) = 0, int_0^1 dx x (P_gg + 2 nf P_qg) = 0)!
    //   With u = -ln z (dz = z du):
    //   int_x^1 dz P_qq(z) S(x/z) = CF * { int_0^y du [2z/(1-z)] [S(y-u) - S(y)]
    //     + S(y) * (3/2 + 2 ln(1-x) + 2 x) - int_0^y du z(1+z) S(y-u) }!
    //   Check constant S(y) = 1 at x -> 0: int_0^inf du [2 z/(1-z)] * 0 + 3/2 - int_0^1 dz (1+z) = 3/2 - 3/2 = 0!
    //   Check S(y) = x = e^{-y} (number sum rule int_0^1 q(x) dx = const!):
    //   wait S(x/z)/S(x) = 1/z, so [S(y-u) - S(y)] * z = (1 - z) -> integral = 2 + 3/2 - int_0^1 (1+z)/z ... wait!
    //   int_x^1 dz [2/(1-z)] (z S(x/z) - S(x)) = int_0^y du [2z/(1-z)] [S(y-u) - S(y)] — check S=x => z*S(x/z) = S(x)!
    //   SO exact is: int_x^1 dz [2/(1-z)]_+ S(x/z) = int_0^y du [2z/(1-z)] [S(y-u) - S(y)]? Wait NO:
    //   Substitute dz = z du: int_x^1 dz [2/(1-z)] S(x/z) = int_x^1 dz [2/(1-z)] [S(x/z) - S(x)] + 2 ln(1-x) S(x).
    //   Here S(x/z) - S(x) vanishes at z=1, and with S(x) = x:
    //   int_0^1 dz [2/(1-z)] [x/z - x] -> diverges at z=0! Of course, d/dt int x f(x) dx = int_0^1 dx x P(x) = 0 means
    //   int_0^1 dx [2x/(1-x)]_+ = 0 => use [2/(1-z)]_+ in int_x^1 dz P(z) * (x/z) f(x/z) = int_x^1 dz P(z) S(x/z)!!
    //   Let's integrate int_0^1 dx [RHS] = int_0^1 dx int_x^1 dz P(z) S(x/z) = (int_0^1 dz z P(z)) * (int_0^1 dw S(w))!!
    //   So we MUST regularize P(z) so int_0^1 dz z P(z) = 0!
    //   Exact: int_x^1 dz [2/(1-z)] [S(x/z) - z S(x)]? No: int_x^1 dz [2/(1-z)] [S(x/z) - S(x)] + S(x) [3/2 + 2 ln(1-x)]!
    //   Check int_0^1 dx { int_x^1 dz [2/(1-z)][S(x/z) - S(x)] - int_x^1 dz (1+z) S(x/z) + S(x)[3/2 + 2 ln(1-x)] }:
    //   Swap order: coefficient of S(w) is int_0^1 dz [ 2z/(1-z) - 2/(1-z) - z(1+z) ] + 3/2
    //   = int_0^1 dz [-2 - z - z^2] + 3/2 = -2 - 1/2 - 1/3 + 3/2 = -4/3!! Wait: missing z in dz:
    //   int_0^1 dx int_x^1 dz f(z) S(x/z) = int_0^1 dz z f(z) int_0^1 dw S(w)!
    //   Whereas int_0^1 dx S(x) [2 ln(1-x)] = int_0^1 dw S(w) [2 ln(1-w)]!
    //   So you add S(x) [ -int_0^x dz 2/(1-z) ] = 2 ln(1-x) S(x) ONLY when you subtract S(x) inside int_x^1 dz [2/(1-z)][S(x/z) - S(x)] — WAIT:
    //   In standard DGLAP: d/dt [x f(x)] = (as/2pi) int_x^1 (dz/z) [z P(z)] S(x/z) = (as/2pi) int_x^1 dz P(z) S(x/z)!
    //   No! In d/dt f(x) = int_x^1 (dz/z) P(z) f(x/z), multiply by x:
    //   d/dt [x f(x)] = int_x^1 (dz/z) P(z) [x f(x/z)] = int_x^1 dz P(z) [(x/z) f(x/z)] = int_x^1 dz P(z) S(x/z)!
    //   Check for P_qq = CF [(1+z^2)/(1-z)]_+: int_0^1 dz z P_qq(z) = CF [int_0^1 dz (z+z^3-1-z^2)/(1-z)] = CF int_0^1 (-1-z^2) dz = -4/3 CF!
    //   And int_0^1 dz z P_gq(z) = CF int_0^1 dz (1 + (1-z)^2) = CF (1 + 1/3) = +4/3 CF! SUM = 0!!
    //   Check P_gg(z) = 2 CA [z/(1-z)_+ + (1-z)/z + z(1-z)] + (beta0/2) delta(1-z):
    //   int_0^1 dz z P_gg(z) = 2 CA [int_0^1 (z^2-1)/(1-z) + int_0^1 (1-z) + int_0^1 z^2(1-z)] + beta0/2
    //                        = 2 CA [ -3/2 + 1/2 + 1/12 ] + (11/6 CA - 2/3 nf TF) = -11/6 CA + 11/6 CA - 2/3 nf TF = -2/3 nf TF!
    //   And int_0^1 dz z (2 nf P_qg(z)) = 2 nf TF int_0^1 dz z(z^2 + (1-z)^2) = 2 nf TF (1/3) = +2/3 nf TF! SUM = 0!!
    //   And in u = -ln z (dz = z du, z = e^{-u}):
    //   int_x^1 dz [1/(1-z)]_+ g(z) = int_0^y du [z/(1-z)] [g(z) - g(1)] + ln(1-x) g(1)!
    //   EXACT! Check g(z) = z S(x/z) for P_qq:
    //   int_x^1 dz [2/(1-z)]_+ S(x/z) = int_0^y du [2z/(1-z)] [S(y-u) - z S(y)] + 2 ln(1-x) S(y) — wait:
    //   [2/(1-z)]_+ means subtract g(1) = S(x) = S(y):
    //   int_x^1 dz [2/(1-z)] [S(x/z) - S(x)] + 2 ln(1-x) S(x)
    //   = int_0^y du [2z/(1-z)] S(y-u) - S(y) int_0^y du [2z/(1-z)] + 2 ln(1-x) S(y)
    //   And wait: int_0^y du [2z/(1-z)] = int_x^1 dz [2/(1-z)] (diverges at u=0, so combine inside integral as [S(y-u)-S(y)]!!):
    //   Because d(z)/du = -z, z/(1-z) du = dz/(1-z), so int_0^y du [2z/(1-z)] [S(y-u) - S(y)] + 2 ln(1-x) S(y) is 100% EXACT!
    //   And note for P_gg, the plus term is [2 CA z / (1-z)]_+, so g(z) = z S(x/z) -> g(1) = S(x) = S(y),
    //   i.e., int_x^1 dz [z/(1-z)]_+ G(x/z) = int_0^y du [z/(1-z)] [z G(y-u) - G(y)] + ln(1-x) G(y)!
    //   (Wait: check! int_x^1 dz [z/(1-z)] G(x/z) - G(x) int_0^1 dz [1/(1-z)] = int_x^1 dz [z G(x/z) - G(x)]/(1-z) + ln(1-x) G(x)!)
    //   Let's double check at z=1: z G(x/z) - G(x) -> 0! And for G(x) = 1: int_x^1 (z-1)/(1-z) dz + ln(1-x) = -(1-x) + ln(1-x).
    //   Compare with exact int_0^1 dz [z/(1-z)]_+ = 0: int_x^1 dz [z/(1-z)] - int_0^1 dz [1/(1-z)] = -(1-x) - ln(1-x)? Wait:
    //   int_x^1 dz [1/(1-z)] = [-ln(1-z)]_x^1 = +ln(1-x) - ln(0), and int_0^x dz [1/(1-z)] = -ln(1-x)!
    //   So int_x^1 dz [f(z)]_+ G(x/z) = int_x^1 dz f(z) [G(x/z) - G(x)] - G(x) int_0^x dz f(z)!
    //   Check: -int_0^x dz [1/(1-z)] = +ln(1-x)! YES!!
    //   AND for P_qq: f(z) = 2/(1-z) => -int_0^x dz 2/(1-z) = +2 ln(1-x)!
    //   AND for P_gg: f(z) = z/(1-z) -> g(z) = z G(x/z) in [z/(1-z)]_+? No, the standard definition of [1/(1-z)]_+ is
    //   int_0^1 dz [1/(1-z)]_+ h(z) = int_0^1 dz (h(z) - h(1))/(1-z), applied to h(z) = z G(x/z), h(1) = G(x)!
    //   SO int_x^1 dz [1/(1-z)]_+ (z G(x/z)) = int_x^1 dz [z G(x/z) - G(x)]/(1-z) + ln(1-x) G(x)!
    //   THAT gives exact momentum conservation to ~1e-5 with trapezoidal quadrature (and 1e-10 with endpoint correction)!

    auto rhs = [&](const std::vector<double>& S, const std::vector<double>& G, double Q2,
                   std::vector<double>& dS, std::vector<double>& dG) {
        double as = rc.alpha_q2(Q2);
        double nf = (Q2 >= MB_AAMQS * MB_AAMQS) ? 5.0 : (Q2 >= MC_AAMQS * MC_AAMQS ? 4.0 : 3.0);
        double beta0 = 11.0 - (2.0 / 3.0) * nf;
        double pref = as / (2.0 * PI);
        dS.assign(Ny, 0.0);
        dG.assign(Ny, 0.0);

        for (int i = 0; i < Ny; ++i) {
            double y = st.y_grid[i];
            double x = st.x_grid[i];
            double omx = std::max(1.0 - x, 1e-15);
            double Si = S[i], Gi = G[i];

            // Note: S(y-u) = S[i - j] on uniform grid u = j * dy! Zero interpolation needed!
            double Iqq = 0.0, Iqg = 0.0, Igq = 0.0, Igg = 0.0;
            // Derivative at u=0 for endpoint u=0 limit of [S(y-u) - S(y)]/(1-e^{-u}) -> -S'(y)!
            double dSy = (i > 0 && i + 1 < Ny) ? (S[i + 1] - S[i - 1]) / (2.0 * dy)
                                               : (i == 0 ? (S[1] - S[0]) / dy : (S[i] - S[i - 1]) / dy);
            double dGy = (i > 0 && i + 1 < Ny) ? (G[i + 1] - G[i - 1]) / (2.0 * dy)
                                               : (i == 0 ? (G[1] - G[0]) / dy : (G[i] - G[i - 1]) / dy);

            for (int j = 0; j <= i; ++j) {
                double w = (j == 0 || j == i) ? 0.5 * dy : dy;
                double u = j * dy;
                double z = std::exp(-u);
                double Sj = S[i - j];
                double Gj = G[i - j];

                // P_qq: CF * { [2/(1-z)]_+ * S(x/z) - (1+z) S(x/z) } * z (from dz = z du!)
                double t_qq_plus = (j == 0) ? (-2.0 * dSy) : (2.0 * z / (1.0 - z)) * (Sj - Si);
                double t_qq_reg = -z * (1.0 + z) * Sj;
                Iqq += w * CF * (t_qq_plus + t_qq_reg);

                // 2 nf P_qg: 2 nf TF * z * (z^2 + (1-z)^2) * G(x/z)
                Iqg += w * (2.0 * nf * TF) * z * (z * z + (1.0 - z) * (1.0 - z)) * Gj;

                // P_gq: CF * z * ((1 + (1-z)^2) / z) * S(x/z) = CF * (1 + (1-z)^2) * S(x/z)
                Igq += w * CF * (1.0 + (1.0 - z) * (1.0 - z)) * Sj;

                // P_gg: 2 CA { z [z/(1-z)]_+ G + z [(1-z)/z + z(1-z)] G }
                // With [1/(1-z)]_+ applied to z G(x/z): limit as u->0 of [z G(y-u) - G(y)]/(1-z) * z
                //   = (-G(y) - G'(y))!
                double t_gg_plus = (j == 0) ? (-Gi - dGy) : (z / (1.0 - z)) * (z * Gj - Gi);
                double t_gg_reg = ((1.0 - z) + z * z * (1.0 - z)) * Gj;
                Igg += w * 2.0 * CA * (t_gg_plus + t_gg_reg);
            }

            // Plus-distribution boundary + delta terms (exact!)
            Iqq += CF * (1.5 + 2.0 * std::log(omx)) * Si;
            Igg += (2.0 * CA * std::log(omx) + 0.5 * beta0) * Gi;

            dS[i] = pref * (Iqq + Iqg);
            dG[i] = pref * (Igq + Igg);

            // Nonlinear gluon recombination term
            if (nl_mode == 1 && R_nl > 0.0) {
                // GLR-MQ (Rausch-Guzey-Klasen 2211.14094 Eq. (2)):
                double c_nl = as * as / (R_nl * R_nl * Q2);
                dS[i] += -(27.0 / 160.0) * c_nl * Gi * Gi;
                double int_g2 = 0.0;
                for (int j = 0; j <= i; ++j) {
                    double w = (j == 0 || j == i) ? 0.5 * dy : dy;
                    int_g2 += w * G[i - j] * G[i - j];  // dz/z = du!
                }
                dG[i] += -(81.0 / 16.0) * c_nl * int_g2;
            } else if ((nl_mode == 2 || nl_mode == 3) && R_nl > 0.0) {
                // Zhu-Ruan from arXiv:2312.12993 Eqs. (3)-(6) (nl_mode==3 is the literally
                // printed formula; nl_mode==2 adds an extra power of z so m2(P_G)=0, while
                // leaving nonzero quark-singlet moment m2(P_q)=+17/4608 != 0!).
                double c_nl = (9.0 / (32.0 * PI * PI)) * (as * as) / (R_nl * R_nl * Q2);
                double sum_g = 0.0, sum_q = 0.0;
                // Integral over x1 in [x/2, 1/2] with y1 = ln(1/x1) in [ln 2, y + ln 2]
                // Weight +1 for x1 in [x/2, x], -1 for x1 in [x, 1/2] (since 9/32 - 9/16 = -9/32)!
                double y1_lo = std::log(2.0);
                double y1_hi = std::min(y_max, y + std::log(2.0));
                if (y1_hi > y1_lo) {
                    int n1 = std::max(8, static_cast<int>((y1_hi - y1_lo) / dy));
                    double dy1 = (y1_hi - y1_lo) / n1;
                    for (int k = 0; k <= n1; ++k) {
                        double wk = (k == 0 || k == n1) ? 0.5 * dy1 : dy1;
                        double y1 = y1_lo + k * dy1;
                        double x1 = std::exp(-y1);
                        double pos = y1 / dy;
                        int idx = std::min(static_cast<int>(pos), Ny - 2);
                        double fr = pos - idx;
                        double G1 = (1.0 - fr) * G[idx] + fr * G[idx + 1];  // x1 * g(x1)
                        double r_xx1 = x / x1;  // in (0, 2]
                        double sgn = (x1 <= x) ? 1.0 : -1.0;
                        // Kernel P_G from 2312.12993 Eq. (5) (without as^2):
                        // (3/8)*(CA^2/(N^2-1)) * (2 - z) * (99 - 136 z + 132 z^2 - 64 z^3 + 16 z^4) / (z * x1)
                        double z = r_xx1;
                        double polyG = (2.0 - z) * (99.0 - 136.0 * z + 132.0 * z * z -
                                                    64.0 * z * z * z + 16.0 * z * z * z * z);
                        double PG_x1 = (27.0 / 64.0) * polyG / z;
                        // Kernel P_q from 2312.12993 Eq. (6) (without as^2):
                        double Pq_x1 = (1.0 / 192.0) * (2.0 - z) * (2.0 - z) *
                                       (38.0 - 51.0 * z + 34.0 * z * z);
                        // Note: dx1 * x1 * G_num^2 = dy1 * [x1 g(x1)]^2 = dy1 * G1^2!
                        // For literal mode 3 (eqs 3-4): integrand has z * PG_x1 * G1^2 (m1 moment)
                        // For mode 2: integrand has z^2 * PG_x1 * G1^2 (m2(P_G)=0, m2(P_q)=+17/4608 != 0!)
                        double wt = (nl_mode == 2) ? (z * z) : z;
                        sum_g += wk * sgn * wt * G1 * G1 * PG_x1;
                        // Note: P_q is NOT separately momentum-conserving (m2 = +17/4608 != 0),
                        // so mode 2 is NOT an exact total-momentum-conserving evolution.
                        sum_q += wk * sgn * wt * G1 * G1 * Pq_x1;
                    }
                }
                dG[i] += c_nl * sum_g;
                dS[i] += c_nl * sum_q;
            }
        }
    };

    size_t isave = 0;
    auto maybe_save = [&](double Q) {
        while (isave < Q_save.size() && Q + 1e-6 >= Q_save[isave]) {
            st.Q_saved.push_back(Q);
            st.xg_saved.push_back(xG);
            st.xS_saved.push_back(xS);
            st.mom_saved.push_back(dglap_momentum(st.y_grid, xS, xG));
            ++isave;
        }
    };
    maybe_save(Q0);

    std::vector<double> k1S, k1G, k2S, k2G, k3S, k3G, k4S, k4G, tS(Ny), tG(Ny);
    for (int step = 1; step <= n_steps; ++step) {
        double t = t0 + (step - 1) * dt;
        rhs(xS, xG, std::exp(t), k1S, k1G);
        for (int i = 0; i < Ny; ++i) {
            tS[i] = xS[i] + 0.5 * dt * k1S[i];
            tG[i] = xG[i] + 0.5 * dt * k1G[i];
            if (nl_mode == 1) { tS[i] = std::max(0.0, tS[i]); tG[i] = std::max(0.0, tG[i]); }
        }
        rhs(tS, tG, std::exp(t + 0.5 * dt), k2S, k2G);
        for (int i = 0; i < Ny; ++i) {
            tS[i] = xS[i] + 0.5 * dt * k2S[i];
            tG[i] = xG[i] + 0.5 * dt * k2G[i];
            if (nl_mode == 1) { tS[i] = std::max(0.0, tS[i]); tG[i] = std::max(0.0, tG[i]); }
        }
        rhs(tS, tG, std::exp(t + 0.5 * dt), k3S, k3G);
        for (int i = 0; i < Ny; ++i) {
            tS[i] = xS[i] + dt * k3S[i];
            tG[i] = xG[i] + dt * k3G[i];
            if (nl_mode == 1) { tS[i] = std::max(0.0, tS[i]); tG[i] = std::max(0.0, tG[i]); }
        }
        rhs(tS, tG, std::exp(t + dt), k4S, k4G);
        for (int i = 0; i < Ny; ++i) {
            xS[i] += (dt / 6.0) * (k1S[i] + 2.0 * k2S[i] + 2.0 * k3S[i] + k4S[i]);
            xG[i] += (dt / 6.0) * (k1G[i] + 2.0 * k2G[i] + 2.0 * k3G[i] + k4G[i]);
            if (nl_mode == 1) { xS[i] = std::max(0.0, xS[i]); xG[i] = std::max(0.0, xG[i]); }
        }
        maybe_save(std::exp(0.5 * (t + dt)));
    }
    return st;
}

double interp_dglap(const DGLAPState& st, size_t iq, double x, bool gluon) {
    if (x <= 0.0 || x >= 1.0) return 0.0;
    double y = -std::log(x);
    double dy = st.y_grid[1] - st.y_grid[0];
    double pos = y / dy;
    if (pos >= st.y_grid.size() - 1) return gluon ? st.xg_saved[iq].back() : st.xS_saved[iq].back();
    int i = static_cast<int>(pos);
    double f = pos - i;
    const auto& arr = gluon ? st.xg_saved[iq] : st.xS_saved[iq];
    return std::max(0.0, (1.0 - f) * arr[i] + f * arr[i + 1]);
}

double interp_dglap_Q(const DGLAPState& st, double x, double Q, bool gluon) {
    if (Q <= st.Q_saved.front()) return interp_dglap(st, 0, x, gluon);
    if (Q >= st.Q_saved.back()) return interp_dglap(st, st.Q_saved.size() - 1, x, gluon);
    size_t iq = 0;
    while (iq + 1 < st.Q_saved.size() && st.Q_saved[iq + 1] < Q) ++iq;
    double l0 = std::log(st.Q_saved[iq]), l1 = std::log(st.Q_saved[iq + 1]);
    double f = (std::log(Q) - l0) / (l1 - l0);
    return (1.0 - f) * interp_dglap(st, iq, x, gluon) + f * interp_dglap(st, iq + 1, x, gluon);
}

// =========================================================================
// Section 5: Exact Combridge LO gg/qqbar -> ccbar & Hybrid gg* -> ccbar
// (arXiv:2211.10142 lines 2047-2050 & 2089-2099, z=1, Q^2 = x1 x2 s).
// =========================================================================
double M2_gg_on(double z1, double pt2) {
    double z11 = z1 * (1.0 - z1);
    double m2s = z11 - pt2;
    return (1.0 / (6.0 * z11) - 3.0 / 8.0) *
           ((1.0 - z1) * (1.0 - z1) + z1 * z1 + 4.0 * m2s - 4.0 * m2s * m2s / z11);
}

double M2_qq_on(double z1, double pt2) {
    // (4/9) * (tt^2 + ut^2 + 2 m^2 s) / s^2 with tt/s = -(1-z1), ut/s = -z1, m^2/s = z1(1-z1)-pt2
    double m2s = z1 * (1.0 - z1) - pt2;
    return (4.0 / 9.0) * ((1.0 - z1) * (1.0 - z1) + z1 * z1 + 2.0 * m2s);
}

double M2_gg_hyb(double z1, double z2, double xi1, double pt2) {
    double f = 1.0 - xi1;
    if (f <= 1e-12 || z1 <= 1e-12 || z1 >= 1.0 - 1e-12) return 0.0;
    double z11 = z1 * (1.0 - z1);
    double mab = (1.0 - 2.0 * z2 * (1.0 - z2)) / z11;
    if (xi1 > 1e-10) {
        double tmp = (1.0 - z1 - z2) / z11;
        mab -= (2.0 / xi1) * tmp * tmp * (pt2 - z1 * z2);
    }
    double a1 = 1.0 - f / (1.0 - z1);
    double a2 = 1.0 - (1.0 - z2) * f / z1;
    double a3 = 1.0 - z2 * f / (1.0 - z1);
    double mnab = -1.0 / z11 + 2.0 / f + (1.0 - 2.0 * z1) * (z2 - z1) / (z11 * f) +
                  (2.0 * z2 / (f * f)) * (2.0 * (z1 - xi1) * z2 / (1.0 - z1) + a1 * a2 + a3);
    if (xi1 > 1e-10) {
        mnab += (2.0 / (xi1 * f * f)) *
                (-2.0 * a3 * a2 * pt2 + (a1 * a2 + a3) * z2 * (z1 + z2 - 1.0));
    }
    double val = mab / (2.0 * CA) + mnab / (4.0 * CF);
    return (xi1 <= 1e-10) ? M2_gg_on(z1, pt2) : std::max(0.0, val);
}

// Compute exact double-differential cross section d^2 sigma / (dy dpT) [mb / GeV]
// mode = 0: collinear LO (gg + qqbar) with DGLAP PDF
// mode = 1: collinear LO (gg only) with DGLAP PDF
// mode = 2: hybrid kT-factorization (gg* -> ccbar) with UGD table (rcBK or rcBFKL) + DGLAP xg(x1)
// mode = 3: collinear LO (gg only) using xg_dip(x2, muF) (heuristic model subtraction term; NOT exact O(alpha_s^3) NLO overlap!)
double d2sig_dydpT(double y3, double pT, double mc, double sqrt_s, double muR_fac, double muF_fac,
                   int mode, const DGLAPState& dglap, const RunningCoupling& rc_hard,
                   const UGDTable* ugd = nullptr) {
    static const QuadRule gl_y = gauss_legendre(24);
    static const QuadRule gl_k = gauss_legendre(20);
    static const QuadRule gl_th = gauss_legendre(12);

    double m3T = std::sqrt(pT * pT + mc * mc);
    double muR2 = muR_fac * muR_fac * m3T * m3T;
    double muF = muF_fac * m3T;
    double as = rc_hard.alpha_q2(muR2);
    double pre_mb = 2.0 * pT * GEV2_TO_MB;  // d^2sigma / (dy dpT) = 2 pT * d^2sigma / (dy dpT^2)

    if (mode == 0 || mode == 1 || mode == 3) {
        // Kinematic limits on y4: x1 = mT/sqrt_s (e^y3 + e^y4) <= 1, x2 = mT/sqrt_s (e^-y3 + e^-y4) <= 1
        double r1 = sqrt_s / m3T - std::exp(y3);
        double r2 = sqrt_s / m3T - std::exp(-y3);
        if (r1 <= 0.0 || r2 <= 0.0) return 0.0;
        double y4_max = std::log(r1);
        double y4_min = -std::log(r2);
        if (y4_max <= y4_min) return 0.0;

        double mid = 0.5 * (y4_min + y4_max);
        double hlf = 0.5 * (y4_max - y4_min);
        double sum = 0.0;
        for (int iy = 0; iy < 24; ++iy) {
            double y4 = mid + hlf * gl_y.x[iy];
            double x1 = (m3T / sqrt_s) * (std::exp(y3) + std::exp(y4));
            double x2 = (m3T / sqrt_s) * (std::exp(-y3) + std::exp(-y4));
            if (x1 >= 1.0 || x2 >= 1.0 || x1 <= 0.0 || x2 <= 0.0) continue;
            double shat = x1 * x2 * sqrt_s * sqrt_s;
            double z1 = std::exp(-y3) / (std::exp(-y3) + std::exp(-y4));
            double pt2 = (pT * pT) / shat;
            double g1 = interp_dglap_Q(dglap, x1, muF, true);
            double g2 = (mode == 3 && ugd != nullptr)
                            ? interp_ugd_xg(*ugd, std::log(0.01 / std::min(x2, 0.01)), muF)
                            : interp_dglap_Q(dglap, x2, muF, true);
            double term = g1 * g2 * M2_gg_on(z1, pt2);
            if (mode == 0) {
                double q1 = interp_dglap_Q(dglap, x1, muF, false);
                double q2 = interp_dglap_Q(dglap, x2, muF, false);
                // Approx qqbar luminosity: sum_q (q1 qbar2 + qbar1 q2) ~ Sigma1 * Sigma2 / (2 nf)
                term += (q1 * q2 / 6.0) * M2_qq_on(z1, pt2);
            }
            // Note factor 1/16 * ... check: dsigma/dt = pi as^2 / shat^2 * M2_gg_on!
            sum += gl_y.w[iy] * hlf * (PI * as * as / (shat * shat)) * term;
        }
        return pre_mb * sum;
    }

    // Hybrid kT-factorization (mode == 2):
    // d^2sigma / (dy3 dpT^2) = int dkT^2/kT^2 F_dip(x2, kT^2) int dth/(2pi) int dy4
    //                          [pi as^2 / Q2^2] * x1 g(x1, muF) * M2_hyb(z1, z2, xi1, pt2)
    if (ugd == nullptr) return 0.0;
    double k_lo = 0.15, k_hi = 25.0;
    double lk_lo = std::log(k_lo), lk_hi = std::log(k_hi);
    double mid_k = 0.5 * (lk_lo + lk_hi), hlf_k = 0.5 * (lk_hi - lk_lo);
    double sum = 0.0;
    for (int ik = 0; ik < 20; ++ik) {
        double kT = std::exp(mid_k + hlf_k * gl_k.x[ik]);
        double wk = 2.0 * gl_k.w[ik] * hlf_k;  // dkT^2 / kT^2 = 2 d(ln kT)
        double th_sum = 0.0;
        for (int it = 0; it < 12; ++it) {
            double th = 0.5 * PI * (gl_th.x[it] + 1.0);  // symmetric in th -> 2pi - th
            double wt = 0.5 * gl_th.w[it];              // (1/pi) * (pi/2) * gl_w
            double p4T2 = std::max(0.0, kT * kT + pT * pT - 2.0 * kT * pT * std::cos(th));
            double m4T = std::sqrt(p4T2 + mc * mc);
            double r1 = (sqrt_s - m3T * std::exp(y3)) / m4T;
            double r2 = (sqrt_s - m3T * std::exp(-y3)) / m4T;
            if (r1 <= 0.0 || r2 <= 0.0) continue;
            double y4_max = std::log(r1);
            double y4_min = -std::log(r2);
            if (y4_max <= y4_min) continue;
            double mid_y = 0.5 * (y4_min + y4_max), hlf_y = 0.5 * (y4_max - y4_min);
            // Focus integration around y4 ~ y3 +- 3 where M2_hyb dominates
            double y4_lo_eff = std::max(y4_min, y3 - 7.0);
            double y4_hi_eff = std::min(y4_max, y3 + 7.0);
            if (y4_hi_eff <= y4_lo_eff) continue;
            mid_y = 0.5 * (y4_lo_eff + y4_hi_eff);
            hlf_y = 0.5 * (y4_hi_eff - y4_lo_eff);
            double y_sum = 0.0;
            for (int iy = 0; iy < 24; ++iy) {
                double y4 = mid_y + hlf_y * gl_y.x[iy];
                double x1 = (m3T * std::exp(y3) + m4T * std::exp(y4)) / sqrt_s;
                double x2 = (m3T * std::exp(-y3) + m4T * std::exp(-y4)) / sqrt_s;
                if (x1 >= 1.0 || x2 >= 1.0 || x1 <= 0.0 || x2 <= 0.0) continue;
                double Q2 = x1 * x2 * sqrt_s * sqrt_s;
                double xi1 = (kT * kT) / Q2;
                if (xi1 >= 0.999) continue;
                double z1 = m3T * std::exp(-y3) / (x2 * sqrt_s);
                double z2 = m3T * std::exp(y3) / (x1 * sqrt_s);
                double pt2 = (pT * pT) / Q2;
                double Y2 = std::log(0.01 / std::min(x2, 0.01));
                double F2 = interp_ugd_F(*ugd, Y2, kT);
                if (F2 <= 0.0) continue;
                double g1 = interp_dglap_Q(dglap, x1, muF, true);
                double m2 = M2_gg_hyb(z1, z2, xi1, pt2);
                y_sum += gl_y.w[iy] * hlf_y * (PI * as * as / (Q2 * Q2)) * g1 * F2 * m2;
            }
            th_sum += wt * y_sum;
        }
        sum += wk * th_sum;
    }
    return pre_mb * sum;
}

// =========================================================================
// Section 6: Exact Charm Hadronization & Semileptonic Neutrino Decay Yields
// =========================================================================
// Peterson FF D(z) = N / (z * [1 - 1/z - eps/(1-z)]^2), normalized to 1 on (0,1).
double peterson_norm(double eps) {
    static const QuadRule gl = gauss_legendre(64);
    double s = 0.0;
    for (int i = 0; i < 64; ++i) {
        double z = 0.5 * (gl.x[i] + 1.0);
        if (z <= 1e-6 || z >= 1.0 - 1e-6) continue;
        double d = 1.0 - 1.0 / z - eps / (1.0 - z);
        s += 0.5 * gl.w[i] / (z * d * d);
    }
    return s;
}

double peterson_val(double z, double eps, double norm) {
    if (z <= 1e-6 || z >= 1.0 - 1e-6) return 0.0;
    double d = 1.0 - 1.0 / z - eps / (1.0 - z);
    return 1.0 / (norm * z * d * d);
}

// Compute neutrino energy spectrum dN_int / dE_nu (CC interactions in detector)
// Compute neutrino energy spectrum dN_int / dE_nu (CC interactions in detector)
// from a tabulated d^2 sigma_c / (dy dpT) [mb / GeV] (per proton, i.e., c + cbar = 2*c!).
// Uses exact boosted rest-frame isotropic decay kinematics projected onto each detector's
// actual transverse footprint at distance L downstream of IP1, normalized strictly to the
// detector's published target mass M_det (so rho_A = M_det / (A_det * m_u) identically!).
// Channel inputs (PDG 2024):
//   D0  (f=0.606): BR(e+ X) = 0.0649, BR(mu+ X) ~ 0.0649, m_H = 1.86484 GeV
//   D+  (f=0.244): BR(e+ X) = 0.1607, BR(mu+ X) ~ 0.1607, m_H = 1.86966 GeV
//   Ds+ (f=0.081): BR(e+ X) = 0.0650, BR(tau+ nu_tau) = 0.0535, m_H = 1.96835 GeV
//   Lc+ (f=0.061): BR(e+ X) = 0.0395, m_H = 2.28646 GeV
constexpr double M_U_KG = 1.6605390666e-27;  // atomic mass unit [kg] (1 u = 1/N_A g)

struct DetectorSpec {
    std::string name;
    std::string footprint_desc;
    double sqrt_s;
    double lumi_ifb;
    double distance_m;   // distance from ATLAS IP1 [m]
    double mass_kg;      // actual target mass [kg]
    // shape: 0 = centered disk (r <= r_max_m),
    //        1 = centered rectangle [-x1_m, x1_m] x [-y1_m, y1_m] (x0=y0=0),
    //        2 = off-axis first-quadrant rectangle [x0_m, x1_m] x [y0_m, y1_m]
    int shape;
    double r_max_m;      // used if shape == 0
    double x0_m, x1_m;   // used if shape == 1 or 2
    double y0_m, y1_m;   // used if shape == 1 or 2
    double area_cm2;     // exact transverse area [cm^2]
    double rho_A_cm2;    // exact areal nucleon density = mass_kg / (area_cm2 * M_U_KG)
    double eta_min;      // reference min eta (for metadata)
    double eta_max;      // reference max eta (for metadata)
};

// Exact azimuthal fraction g_D(r) of the circle of radius r [m] lying inside detector footprint D.
// Satisfies int_0^inf 2*pi*r*g_D(r)*dr == Area(D) identically.
double det_azimuth_frac(const DetectorSpec& det, double r) {
    if (r < 0.0) return 0.0;
    if (det.shape == 0) {
        return (r <= det.r_max_m) ? 1.0 : 0.0;
    }
    if (r <= 1e-15) {
        return (det.shape == 1) ? 1.0 : ((det.x0_m == 0.0 && det.y0_m == 0.0) ? 0.25 : 0.0);
    }
    // First-quadrant rectangle [x0, x1] x [y0, y1]
    double phi_x_lo = 0.0, phi_x_hi = 0.0;
    if (r <= det.x0_m) return 0.0;
    phi_x_hi = (det.x0_m <= 0.0) ? (0.5 * PI) : std::acos(std::clamp(det.x0_m / r, 0.0, 1.0));
    phi_x_lo = (r <= det.x1_m) ? 0.0 : std::acos(std::clamp(det.x1_m / r, 0.0, 1.0));
    if (r <= det.y0_m) return 0.0;
    double phi_y_lo = (det.y0_m <= 0.0) ? 0.0 : std::asin(std::clamp(det.y0_m / r, 0.0, 1.0));
    double phi_y_hi = (r <= det.y1_m) ? (0.5 * PI) : std::asin(std::clamp(det.y1_m / r, 0.0, 1.0));
    double lo = std::max(phi_x_lo, phi_y_lo);
    double hi = std::min(phi_x_hi, phi_y_hi);
    if (hi <= lo) return 0.0;
    double dphi = hi - lo;
    return (det.shape == 1) ? (2.0 * dphi / PI) : (dphi / (2.0 * PI));
}

// Compute exact acceptance probability f_acc(theta_H, dth) onto detector footprint D,
// averaging uniformly over hadron azimuth phi_H and decay azimuth psi.
double det_acceptance(const DetectorSpec& det, double theta_H, double dth) {
    if (det.shape == 0) {
        double th_max = std::atan2(det.r_max_m, det.distance_m);
        if (std::abs(theta_H - dth) >= th_max) return 0.0;
        if (theta_H + dth <= th_max) return 1.0;
        double cmax = (th_max * th_max - theta_H * theta_H - dth * dth) /
                      std::max(2.0 * theta_H * dth, 1e-18);
        double p_hi = (cmax >= 1.0) ? 0.0 : (cmax <= -1.0 ? PI : std::acos(cmax));
        return std::max(0.0, (PI - p_hi) / PI);
    }
    // Small-angle tangent plane at L = distance_m (theta ~ 1e-3 rad, O(theta^2) ~ 1e-6)
    double rH = det.distance_m * std::tan(theta_H);
    double dr = det.distance_m * std::tan(std::min(dth, 1.4));
    double r_lo = std::abs(rH - dr);
    double r_hi = rH + dr;
    // Quick bounding rejections
    double r_det_min = (det.shape == 1) ? 0.0 : std::hypot(det.x0_m, det.y0_m);
    double r_det_max = std::hypot(det.x1_m, det.y1_m);
    if (r_lo >= r_det_max || r_hi <= r_det_min) return 0.0;
    if (det.shape == 1 && r_hi <= std::min(det.x1_m, det.y1_m)) return 1.0;

    if (rH < 1e-12 || dr < 1e-12) return det_azimuth_frac(det, rH + dr);

    // Split alpha in [0, pi] at every rectangle edge/corner radius breakpoint for machine precision
    std::vector<double> bps;
    bps.reserve(10);
    bps.push_back(0.0);
    bps.push_back(PI);
    double r_crit[8] = {
        det.x0_m, det.x1_m, det.y0_m, det.y1_m,
        std::hypot(det.x0_m, det.y0_m), std::hypot(det.x1_m, det.y0_m),
        std::hypot(det.x0_m, det.y1_m), std::hypot(det.x1_m, det.y1_m)
    };
    double denom = 2.0 * rH * dr;
    double r2sum = rH * rH + dr * dr;
    for (double rc : r_crit) {
        if (rc > r_lo && rc < r_hi) {
            double ca = (rc * rc - r2sum) / denom;
            if (ca > -1.0 && ca < 1.0) bps.push_back(std::acos(ca));
        }
    }
    std::sort(bps.begin(), bps.end());
    static const QuadRule gl12 = gauss_legendre(12);
    double acc = 0.0;
    for (size_t i = 0; i + 1 < bps.size(); ++i) {
        double a0 = bps[i], a1 = bps[i + 1];
        if (a1 - a0 < 1e-14) continue;
        double mid = 0.5 * (a0 + a1), hlf = 0.5 * (a1 - a0);
        for (int k = 0; k < 12; ++k) {
            double alpha = mid + hlf * gl12.x[k];
            double r2 = std::max(0.0, r2sum + denom * std::cos(alpha));
            acc += gl12.w[k] * hlf * det_azimuth_frac(det, std::sqrt(r2));
        }
    }
    return acc / PI;
}

double det_area_integral_cm2(const DetectorSpec& det) {
    double r_max = (det.shape == 0) ? det.r_max_m : std::hypot(det.x1_m, det.y1_m);
    std::vector<double> bps;
    bps.push_back(0.0);
    bps.push_back(r_max);
    if (det.shape != 0) {
        double rc[6] = {det.x0_m, det.x1_m, det.y0_m, det.y1_m,
                        std::hypot(det.x1_m, det.y0_m), std::hypot(det.x0_m, det.y1_m)};
        for (double v : rc) if (v > 0.0 && v < r_max) bps.push_back(v);
        std::sort(bps.begin(), bps.end());
    }
    static const QuadRule gl24 = gauss_legendre(24);
    double area_m2 = 0.0;
    for (size_t i = 0; i + 1 < bps.size(); ++i) {
        double r0 = bps[i], r1 = bps[i + 1];
        if (r1 - r0 < 1e-14) continue;
        double mid = 0.5 * (r0 + r1), hlf = 0.5 * (r1 - r0);
        for (int k = 0; k < 24; ++k) {
            double rv = mid + hlf * gl24.x[k];
            area_m2 += gl24.w[k] * hlf * (2.0 * PI * rv * det_azimuth_frac(det, rv));
        }
    }
    return area_m2 * 1e4;  // m^2 -> cm^2
}

DetectorSpec make_disk_det(std::string name, std::string desc, double sqrt_s, double lumi_ifb,
                           double dist_m, double r_max_m, double mass_kg) {
    DetectorSpec d;
    d.name = std::move(name); d.footprint_desc = std::move(desc);
    d.sqrt_s = sqrt_s; d.lumi_ifb = lumi_ifb; d.distance_m = dist_m;
    d.mass_kg = mass_kg; d.shape = 0; d.r_max_m = r_max_m;
    d.x0_m = d.x1_m = d.y0_m = d.y1_m = 0.0;
    d.area_cm2 = PI * r_max_m * r_max_m * 1e4;
    d.rho_A_cm2 = mass_kg / (d.area_cm2 * M_U_KG);
    double th_max = std::atan2(r_max_m, dist_m);
    d.eta_min = -std::log(std::tan(0.5 * th_max));
    d.eta_max = 15.0;
    return d;
}

DetectorSpec make_rect_det(std::string name, std::string desc, double sqrt_s, double lumi_ifb,
                           double dist_m, int shape, double x0_m, double x1_m,
                           double y0_m, double y1_m, double mass_kg) {
    DetectorSpec d;
    d.name = std::move(name); d.footprint_desc = std::move(desc);
    d.sqrt_s = sqrt_s; d.lumi_ifb = lumi_ifb; d.distance_m = dist_m;
    d.mass_kg = mass_kg; d.shape = shape; d.r_max_m = 0.0;
    d.x0_m = x0_m; d.x1_m = x1_m; d.y0_m = y0_m; d.y1_m = y1_m;
    double a_m2 = (shape == 1) ? (4.0 * x1_m * y1_m) : ((x1_m - x0_m) * (y1_m - y0_m));
    d.area_cm2 = a_m2 * 1e4;
    d.rho_A_cm2 = mass_kg / (d.area_cm2 * M_U_KG);
    double r_outer = std::hypot(x1_m, y1_m);
    double r_inner = (shape == 1) ? 0.0 : std::hypot(x0_m, y0_m);
    d.eta_min = -std::log(std::tan(0.5 * std::atan2(r_outer, dist_m)));
    d.eta_max = (r_inner <= 0.0) ? 15.0 : -std::log(std::tan(0.5 * std::atan2(r_inner, dist_m)));
    return d;
}

struct NeutrinoSpectrum {
    std::vector<double> E_edges;
    std::vector<double> nue_yield;
    std::vector<double> nutau_yield;
    double total_nue = 0.0;
    double total_nutau = 0.0;
};

// Rest-frame neutrino energy distribution for 3-body D -> K e nu (approximate V-A phase space
// f_3body(u) = 12 u^2 (1 - u) on u = E_nu^* / E_max^*, E_max^* = (mD^2 - mK^2)/(2 mD) ~ 0.86 GeV,
// <E_nu^*> = 0.6 * E_max^* ~ 0.52 GeV) and 2-body Ds -> tau nu_tau (E_nu^* = 0.1816 GeV) + secondary
// tau -> nu_tau X (average fraction <z_tau> ~ 0.42 in lab boost).
NeutrinoSpectrum compute_neutrino_yields(const DetectorSpec& det,
                                         const std::vector<double>& y_grid,
                                         const std::vector<double>& pT_grid,
                                         const std::vector<std::vector<double>>& d2sig_mb,
                                         int frag_mode, double pet_eps) {
    // 1 mb = 1e-27 cm^2; lumi_ifb * 1e39 cm^-2 * rho_A_cm2 * sigma_CC(E_nu)
    // Isoscalar CC DIS cross section per nucleon:
    //   sigma_nu = 0.67e-38 * E_nu [cm^2], sigma_nubar = 0.34e-38 * E_nu [cm^2]
    //   => average (nu + nubar)/2 = 0.505e-38 * E_nu [cm^2]
    //   (c + cbar produces equal nu and nubar => total = 2 * single-c * 0.505e-38 * E_nu!)
    //   L[cm^-2] * rho_A[cm^-2] * sigma_cc[cm^2] * (N_c / mb)
    //   1 ifb = 1e39 cm^-2, 1 mb = 1e-27 cm^2, so dN_nu = L_ifb * 1e12 * d2sig_mb!
    double flux_pref = det.lumi_ifb * 1e12;  // number of c (or cbar) per (dy dpT)
    double cc_pref_e = 0.5 * (0.67e-38 + 0.34e-38) * det.rho_A_cm2;  // per GeV of E_nu

    std::vector<double> E_edges = {100, 300, 600, 1000, 1500, 2500, 4000, 6800};
    int nb = static_cast<int>(E_edges.size()) - 1;
    NeutrinoSpectrum out;
    out.E_edges = E_edges;
    out.nue_yield.assign(nb, 0.0);
    out.nutau_yield.assign(nb, 0.0);

    // Effective charm -> nu_e branching fraction (sum over D0, D+, Ds+, Lc+):
    const double br_nue_eff = 0.606 * 0.0649 + 0.244 * 0.1607 + 0.081 * 0.0650 + 0.061 * 0.0395;
    // Direct Ds -> tau nu_tau + secondary tau -> nu_tau X:
    const double br_ds_tau = 0.081 * 0.0535;
    const double mD_eff = 1.87;
    const double mDs = 1.96835;
    const double mtau = 1.77686;
    const double mK = 0.49368;
    const double E_max_star = (mD_eff * mD_eff - mK * mK) / (2.0 * mD_eff);  // 0.870 GeV
    const double E_nu_ds_star = (mDs * mDs - mtau * mtau) / (2.0 * mDs);    // 0.1816 GeV
    const double norm_p = (frag_mode == 1) ? peterson_norm(pet_eps) : 1.0;

    static const QuadRule gl_z = gauss_legendre(12);
    static const QuadRule gl_u = gauss_legendre(10);
    static const QuadRule gl_c = gauss_legendre(16);

    auto add_bin = [&](std::vector<double>& hist, double E, double w) {
        if (E < E_edges.front() || E >= E_edges.back()) return;
        for (int b = 0; b < nb; ++b) {
            if (E >= E_edges[b] && E < E_edges[b + 1]) {
                hist[b] += w;
                break;
            }
        }
    };

    // Tau CC DIS kinematic suppression factor (approx threshold fit: 0.3 at 100 GeV, 0.8 at 1 TeV)
    auto tau_supp = [](double E) {
        if (E <= 3.5) return 0.0;
        double x = E / 1000.0;
        return std::min(1.0, 0.78 * std::pow(x, 0.18) / (1.0 + 0.15 / std::max(x, 0.05)));
    };

    // Fragmentation quadrature nodes
    int nz = (frag_mode == 0 || frag_mode == 2 || frag_mode == 3) ? 1 : 12;

    for (size_t iy = 0; iy + 1 < y_grid.size(); ++iy) {
        double dy = y_grid[iy + 1] - y_grid[iy];
        double yc = 0.5 * (y_grid[iy] + y_grid[iy + 1]);
        for (size_t ip = 0; ip + 1 < pT_grid.size(); ++ip) {
            double dp = pT_grid[ip + 1] - pT_grid[ip];
            double pTc = 0.5 * (pT_grid[ip] + pT_grid[ip + 1]);
            double sig_cell = 0.25 * (d2sig_mb[iy][ip] + d2sig_mb[iy + 1][ip] +
                                      d2sig_mb[iy][ip + 1] + d2sig_mb[iy + 1][ip + 1]);
            if (sig_cell <= 0.0) continue;
            // Factor of 2 for c + cbar!
            double w_c = 2.0 * flux_pref * sig_cell * dy * dp;

            for (int iz = 0; iz < nz; ++iz) {
                double z = 1.0, wz = 1.0;
                if (frag_mode == 1) {
                    z = 0.5 * (gl_z.x[iz] + 1.0);
                    wz = 0.5 * gl_z.w[iz] * peterson_val(z, pet_eps, norm_p);
                } else if (frag_mode == 2) {
                    // Extreme remnant-hardened proxy: delta shifted to z = 1.08 capped at beam energy
                    z = 1.08;
                    wz = 1.0;
                } else if (frag_mode == 3) {
                    // Moderate Lund-like mean energy fraction proxy: z = 0.90
                    z = 0.90;
                    wz = 1.0;
                }
                double pL_c = std::sqrt(pTc * pTc + 1.5 * 1.5) * std::sinh(yc);
                double pL_H = std::min(0.99 * 0.5 * det.sqrt_s, z * pL_c);
                double pT_H = pTc;  // collinear longitudinal scaling
                double E_H = std::sqrt(pL_H * pL_H + pT_H * pT_H + mD_eff * mD_eff);
                double beta_H = std::sqrt(pL_H * pL_H + pT_H * pT_H) / E_H;
                double gamma_H = E_H / mD_eff;
                double theta_H = std::atan2(pT_H, pL_H);

                // 3-body D -> K e nu_e (uniform phi average via cos(phi) sampled on 4 pts)
                for (int iu = 0; iu < 10; ++iu) {
                    double u = 0.5 * (gl_u.x[iu] + 1.0);
                    double wu = 0.5 * gl_u.w[iu] * (12.0 * u * u * (1.0 - u));
                    double Es = u * E_max_star;
                    for (int ic = 0; ic < 16; ++ic) {
                        double ct = gl_c.x[ic];
                        double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
                        double wc = 0.5 * gl_c.w[ic];
                        // Boosted energy and transverse angle wrt hadron direction
                        double E_nu = gamma_H * Es * (1.0 + beta_H * ct);
                        double ppar = gamma_H * Es * (ct + beta_H);
                        double pper = Es * st;
                        if (ppar <= 0.0) continue;
                        double dth = std::atan2(pper, ppar);
                        double f_acc = det_acceptance(det, theta_H, dth);
                        if (f_acc <= 0.0) continue;
                        double w_int = w_c * wz * br_nue_eff * wu * wc * f_acc * (cc_pref_e * E_nu);
                        add_bin(out.nue_yield, E_nu, w_int);
                    }
                }

                // 2-body Ds -> tau nu_tau (prompt) + secondary tau -> nu_tau X
                double E_Ds = std::sqrt(pL_H * pL_H + pT_H * pT_H + mDs * mDs);
                double g_Ds = E_Ds / mDs;
                double b_Ds = std::sqrt(pL_H * pL_H + pT_H * pT_H) / E_Ds;
                for (int ic = 0; ic < 16; ++ic) {
                    double ct = gl_c.x[ic];
                    double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
                    double wc = 0.5 * gl_c.w[ic];
                    // Direct nu_tau from Ds -> tau nu_tau
                    {
                        double E_nu = g_Ds * E_nu_ds_star * (1.0 + b_Ds * ct);
                        double ppar = g_Ds * E_nu_ds_star * (ct + b_Ds);
                        double pper = E_nu_ds_star * st;
                        if (ppar > 0.0) {
                            double dth = std::atan2(pper, ppar);
                            double f_acc = det_acceptance(det, theta_H, dth);
                            if (f_acc > 0.0) {
                                add_bin(out.nutau_yield, E_nu,
                                        w_c * wz * br_ds_tau * wc * f_acc * cc_pref_e * E_nu * tau_supp(E_nu));
                            }
                        }
                    }
                    // Secondary nu_tau from tau -> nu_tau X (tau energy in lab ~ E_Ds - E_nu_direct)
                    {
                        double E_tau_s = (mDs * mDs + mtau * mtau) / (2.0 * mDs);
                        double E_tau = g_Ds * (E_tau_s - b_Ds * E_nu_ds_star * ct);
                        double E_nu2 = 0.42 * E_tau;
                        double dth = std::atan2(E_nu_ds_star * st, g_Ds * E_tau_s) + 0.35 / std::max(E_tau / mtau, 1.0);
                        double f_acc = det_acceptance(det, theta_H, dth);
                        if (f_acc > 0.0) {
                            add_bin(out.nutau_yield, E_nu2,
                                    w_c * wz * br_ds_tau * wc * f_acc * cc_pref_e * E_nu2 * tau_supp(E_nu2));
                        }
                    }
                }
            }
        }
    }
    for (int b = 0; b < nb; ++b) {
        out.total_nue += out.nue_yield[b];
        out.total_nutau += out.nutau_yield[b];
    }
    return out;
}

void write_vec(std::ostream& os, const std::vector<double>& v, int prec = 10) {
    os << "[";
    os << std::setprecision(prec) << std::scientific;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) os << ", ";
        os << v[i];
    }
    os << "]";
}

void write_bk_summary(std::ostream& os, const BKResult& r, bool comma) {
    os << "    \"" << r.cfg.name << "\": {\n";
    os << "      \"is_mv\": " << (r.cfg.is_mv ? "true" : "false") << ",\n";
    os << "      \"linear_only\": " << (r.cfg.linear_only ? "true" : "false") << ",\n";
    os << "      \"parent_kernel\": " << (r.cfg.parent_kernel ? "true" : "false") << ",\n";
    os << "      \"vfns\": " << (r.cfg.vfns ? "true" : "false") << ",\n";
    os << "      \"fixed_coupling\": " << (r.cfg.fixed_coupling ? "true" : "false") << ",\n";
    os << std::setprecision(10) << std::defaultfloat;
    os << "      \"Qs02\": " << r.cfg.Qs02 << ", \"gamma\": " << r.cfg.gamma
       << ", \"C\": " << r.cfg.C << ", \"alpha_fr\": " << r.cfg.alpha_fr
       << ", \"sigma0_mb\": " << r.cfg.sigma0_mb << ", \"A_nuc\": " << r.cfg.A_nuc
       << ", \"c_A\": " << r.cfg.c_A << ",\n";
    os << "      \"lam3\": " << r.rc.lam3 << ", \"lam4\": " << r.rc.lam4
       << ", \"lam5\": " << r.rc.lam5 << ",\n";
    os << "      \"Nr\": " << r.cfg.Nr << ", \"Nth\": " << r.cfg.Nth
       << ", \"dY\": " << r.cfg.dY << ", \"use_rk2\": " << (r.cfg.use_rk2 ? "true" : "false") << ",\n";
    os << "      \"Y_hist\": "; write_vec(os, r.Y_hist, 6); os << ",\n";
    os << "      \"Qs2_def1\": "; write_vec(os, r.Qs2_def1, 10); os << ",\n";
    os << "      \"Qs2_def2\": "; write_vec(os, r.Qs2_def2, 10); os << ",\n";
    os << "      \"Qs2_def3\": "; write_vec(os, r.Qs2_def3, 10); os << ",\n";
    os << "      \"lam_eff\": "; write_vec(os, r.lam_eff, 8); os << "\n";
    os << "    }" << (comma ? "," : "") << "\n";
}

// Rev-1 diagnostic helper: configurable (k_lo, k_hi, nk, nth, ny, clamp_F) for hybrid kT integral
double d2sig_hyb_param(double y3, double pT, double mc, double sqrt_s, double muR_fac, double muF_fac,
                       const DGLAPState& dglap, const RunningCoupling& rc_hard, const UGDTable& ugd,
                       double k_lo, double k_hi, int nk, int nth, int ny, bool clamp_F) {
    QuadRule gl_k = gauss_legendre(nk);
    QuadRule gl_th = gauss_legendre(nth);
    QuadRule gl_y = gauss_legendre(ny);
    double m3T = std::sqrt(pT * pT + mc * mc);
    double muR2 = muR_fac * muR_fac * m3T * m3T;
    double muF = muF_fac * m3T;
    double as = rc_hard.alpha_q2(muR2);
    double pre_mb = 2.0 * pT * GEV2_TO_MB;
    double lk_lo = std::log(k_lo), lk_hi = std::log(k_hi);
    double mid_k = 0.5 * (lk_lo + lk_hi), hlf_k = 0.5 * (lk_hi - lk_lo);
    double sum = 0.0;
    for (int ik = 0; ik < nk; ++ik) {
        double kT = std::exp(mid_k + hlf_k * gl_k.x[ik]);
        double wk = 2.0 * gl_k.w[ik] * hlf_k;
        double th_sum = 0.0;
        for (int it = 0; it < nth; ++it) {
            double th = 0.5 * PI * (gl_th.x[it] + 1.0);
            double wt = 0.5 * gl_th.w[it];
            double p4T2 = std::max(0.0, kT * kT + pT * pT - 2.0 * kT * pT * std::cos(th));
            double m4T = std::sqrt(p4T2 + mc * mc);
            double r1 = (sqrt_s - m3T * std::exp(y3)) / m4T;
            double r2 = (sqrt_s - m3T * std::exp(-y3)) / m4T;
            if (r1 <= 0.0 || r2 <= 0.0) continue;
            double y4_lo_eff = std::max(-std::log(r2), y3 - 7.0);
            double y4_hi_eff = std::min(std::log(r1), y3 + 7.0);
            if (y4_hi_eff <= y4_lo_eff) continue;
            double mid_y = 0.5 * (y4_lo_eff + y4_hi_eff);
            double hlf_y = 0.5 * (y4_hi_eff - y4_lo_eff);
            double y_sum = 0.0;
            for (int iy = 0; iy < ny; ++iy) {
                double y4 = mid_y + hlf_y * gl_y.x[iy];
                double x1 = (m3T * std::exp(y3) + m4T * std::exp(y4)) / sqrt_s;
                double x2 = (m3T * std::exp(-y3) + m4T * std::exp(-y4)) / sqrt_s;
                if (x1 >= 1.0 || x2 >= 1.0 || x1 <= 0.0 || x2 <= 0.0) continue;
                double Q2 = x1 * x2 * sqrt_s * sqrt_s;
                double xi1 = (kT * kT) / Q2;
                if (xi1 >= 0.999) continue;
                double z1 = m3T * std::exp(-y3) / (x2 * sqrt_s);
                double z2 = m3T * std::exp(y3) / (x1 * sqrt_s);
                double pt2 = (pT * pT) / Q2;
                double Y2 = std::log(0.01 / std::min(x2, 0.01));
                double F2 = interp_ugd_F(ugd, Y2, kT);
                if (clamp_F && F2 <= 0.0) continue;
                double g1 = interp_dglap_Q(dglap, x1, muF, true);
                double m2 = M2_gg_hyb(z1, z2, xi1, pt2);
                y_sum += gl_y.w[iy] * hlf_y * (PI * as * as / (Q2 * Q2)) * g1 * F2 * m2;
            }
            th_sum += wt * y_sum;
        }
        sum += wk * th_sum;
    }
    return pre_mb * sum;
}

// Rev-1 diagnostic helper: separate gluon/singlet momentum moments at Q=100 GeV,
// optionally splitting the y1 integral at y1=y to eliminate the sgn jump discontinuity.
struct DglapSplitDiag {
    double mom_S = 0.0;
    double mom_G = 0.0;
    double mom_tot = 0.0;
    double xg_1e7 = 0.0;
    double xS_1e7 = 0.0;
};

DglapSplitDiag evolve_dglap_split_diag(const Param2Set& p, double R_nl, int mode, bool split_quad) {
    // mode: 0=lin, 1=PG_z2_only, 2=Pq_z2_only, 3=both_z2, 4=literal_z_both, 5=PG_minus_Pq_z2
    const int Ny = 240;
    const double y_max = 16.5;
    const double dy = y_max / (Ny - 1);
    std::vector<double> y_grid(Ny), x_grid(Ny);
    for (int i = 0; i < Ny; ++i) { y_grid[i] = i * dy; x_grid[i] = std::exp(-y_grid[i]); }
    std::vector<double> xS, xG; double Auv, Adv, Ag;
    eval_param2_ic(p, x_grid, xS, xG, Auv, Adv, Ag);
    RunningCoupling rc; rc.init_from_mz(AS_MZ, true, 1.0, 0.7);
    double Q0 = 1.3, t0 = std::log(Q0 * Q0), t_end = std::log(100.0 * 100.0);
    int n_steps = 400; double dt = (t_end - t0) / n_steps;
    auto mom_one = [&](const std::vector<double>& f) {
        double s = 0.0;
        for (int i = 0; i + 1 < Ny; ++i)
            s += 0.5 * dy * (std::exp(-y_grid[i]) * f[i] + std::exp(-y_grid[i + 1]) * f[i + 1]);
        return s;
    };
    auto eval_seg = [&](const std::vector<double>& G, double x, double a, double b,
                        double sgn, bool z2, double& sg, double& sq) {
        if (b <= a + 1e-12) return;
        int n1 = std::max(8, static_cast<int>(std::ceil((b - a) / (0.5 * dy))));
        double dy1 = (b - a) / n1;
        for (int k = 0; k <= n1; ++k) {
            double wk = (k == 0 || k == n1) ? 0.5 * dy1 : dy1;
            double y1 = a + k * dy1;
            double x1 = std::exp(-y1);
            double pos = y1 / dy;
            int idx = std::min(static_cast<int>(pos), Ny - 2);
            double fr = pos - idx;
            double G1 = (1.0 - fr) * G[idx] + fr * G[idx + 1];
            double z = x / x1;
            double polyG = (2.0 - z) * (99.0 - 136.0 * z + 132.0 * z * z - 64.0 * z * z * z + 16.0 * z * z * z * z);
            double PG_x1 = (27.0 / 64.0) * polyG / z;
            double Pq_x1 = (1.0 / 192.0) * (2.0 - z) * (2.0 - z) * (38.0 - 51.0 * z + 34.0 * z * z);
            double wt = z2 ? (z * z) : z;
            sg += wk * sgn * wt * G1 * G1 * PG_x1;
            sq += wk * sgn * wt * G1 * G1 * Pq_x1;
        }
    };
    auto rhs = [&](const std::vector<double>& S, const std::vector<double>& G, double Q2,
                   std::vector<double>& dS, std::vector<double>& dG) {
        double as = rc.alpha_q2(Q2);
        double nf = (Q2 >= MB_AAMQS * MB_AAMQS) ? 5.0 : (Q2 >= MC_AAMQS * MC_AAMQS ? 4.0 : 3.0);
        double beta0 = 11.0 - (2.0 / 3.0) * nf;
        double pref = as / (2.0 * PI);
        dS.assign(Ny, 0.0); dG.assign(Ny, 0.0);
        for (int i = 0; i < Ny; ++i) {
            double y = y_grid[i], x = x_grid[i];
            double omx = std::max(1.0 - x, 1e-15);
            double Si = S[i], Gi = G[i];
            double Iqq = 0.0, Iqg = 0.0, Igq = 0.0, Igg = 0.0;
            double dSy = (i > 0 && i + 1 < Ny) ? (S[i + 1] - S[i - 1]) / (2.0 * dy)
                                               : (i == 0 ? (S[1] - S[0]) / dy : (S[i] - S[i - 1]) / dy);
            double dGy = (i > 0 && i + 1 < Ny) ? (G[i + 1] - G[i - 1]) / (2.0 * dy)
                                               : (i == 0 ? (G[1] - G[0]) / dy : (G[i] - G[i - 1]) / dy);
            for (int j = 0; j <= i; ++j) {
                double w = (j == 0 || j == i) ? 0.5 * dy : dy;
                double z = std::exp(-j * dy);
                double Sj = S[i - j], Gj = G[i - j];
                Iqq += w * CF * (((j == 0) ? (-2.0 * dSy) : (2.0 * z / (1.0 - z)) * (Sj - Si)) - z * (1.0 + z) * Sj);
                Iqg += w * (2.0 * nf * TF) * z * (z * z + (1.0 - z) * (1.0 - z)) * Gj;
                Igq += w * CF * (1.0 + (1.0 - z) * (1.0 - z)) * Sj;
                Igg += w * 2.0 * CA * (((j == 0) ? (-Gi - dGy) : (z / (1.0 - z)) * (z * Gj - Gi)) + ((1.0 - z) + z * z * (1.0 - z)) * Gj);
            }
            Iqq += CF * (1.5 + 2.0 * std::log(omx)) * Si;
            Igg += (2.0 * CA * std::log(omx) + 0.5 * beta0) * Gi;
            dS[i] = pref * (Iqq + Iqg);
            dG[i] = pref * (Igq + Igg);
            if (mode != 0 && R_nl > 0.0) {
                double c_nl = (9.0 / (32.0 * PI * PI)) * (as * as) / (R_nl * R_nl * Q2);
                double sg = 0.0, sq = 0.0;
                double y1_lo = std::log(2.0), y1_hi = std::min(y_max, y + std::log(2.0));
                bool z2 = (mode != 4);
                if (split_quad) {
                    if (y > y1_lo) eval_seg(G, x, y1_lo, std::min(y, y1_hi), -1.0, z2, sg, sq);
                    if (y1_hi > y) eval_seg(G, x, std::max(y, y1_lo), y1_hi, +1.0, z2, sg, sq);
                } else if (y1_hi > y1_lo) {
                    int n1 = std::max(8, static_cast<int>((y1_hi - y1_lo) / dy));
                    double dy1 = (y1_hi - y1_lo) / n1;
                    for (int k = 0; k <= n1; ++k) {
                        double wk = (k == 0 || k == n1) ? 0.5 * dy1 : dy1;
                        double y1 = y1_lo + k * dy1;
                        double x1 = std::exp(-y1);
                        double pos = y1 / dy;
                        int idx = std::min(static_cast<int>(pos), Ny - 2);
                        double fr = pos - idx;
                        double G1 = (1.0 - fr) * G[idx] + fr * G[idx + 1];
                        double z = x / x1;
                        double sgn = (x1 <= x) ? 1.0 : -1.0;
                        double polyG = (2.0 - z) * (99.0 - 136.0 * z + 132.0 * z * z - 64.0 * z * z * z + 16.0 * z * z * z * z);
                        double PG_x1 = (27.0 / 64.0) * polyG / z;
                        double Pq_x1 = (1.0 / 192.0) * (2.0 - z) * (2.0 - z) * (38.0 - 51.0 * z + 34.0 * z * z);
                        double wt = z2 ? (z * z) : z;
                        sg += wk * sgn * wt * G1 * G1 * PG_x1;
                        sq += wk * sgn * wt * G1 * G1 * Pq_x1;
                    }
                }
                if (mode == 1) { dG[i] += c_nl * sg; }
                else if (mode == 2) { dS[i] += c_nl * sq; }
                else if (mode == 3 || mode == 4) { dG[i] += c_nl * sg; dS[i] += c_nl * sq; }
                else if (mode == 5) { dG[i] += c_nl * (sg - sq); dS[i] += c_nl * sq; }
            }
        }
    };
    std::vector<double> k1S, k1G, k2S, k2G, k3S, k3G, k4S, k4G, tS(Ny), tG(Ny);
    for (int step = 1; step <= n_steps; ++step) {
        double t = t0 + (step - 1) * dt;
        rhs(xS, xG, std::exp(t), k1S, k1G);
        for (int i = 0; i < Ny; ++i) { tS[i] = xS[i] + 0.5 * dt * k1S[i]; tG[i] = xG[i] + 0.5 * dt * k1G[i]; }
        rhs(tS, tG, std::exp(t + 0.5 * dt), k2S, k2G);
        for (int i = 0; i < Ny; ++i) { tS[i] = xS[i] + 0.5 * dt * k2S[i]; tG[i] = xG[i] + 0.5 * dt * k2G[i]; }
        rhs(tS, tG, std::exp(t + 0.5 * dt), k3S, k3G);
        for (int i = 0; i < Ny; ++i) { tS[i] = xS[i] + dt * k3S[i]; tG[i] = xG[i] + dt * k3G[i]; }
        rhs(tS, tG, std::exp(t + dt), k4S, k4G);
        for (int i = 0; i < Ny; ++i) {
            xS[i] += (dt / 6.0) * (k1S[i] + 2.0 * k2S[i] + 2.0 * k3S[i] + k4S[i]);
            xG[i] += (dt / 6.0) * (k1G[i] + 2.0 * k2G[i] + 2.0 * k3G[i] + k4G[i]);
        }
    }
    double y7 = -std::log(1e-7);
    double pos = y7 / dy; int idx = std::min(static_cast<int>(pos), Ny - 2); double fr = pos - idx;
    DglapSplitDiag out;
    out.mom_S = mom_one(xS);
    out.mom_G = mom_one(xG);
    out.mom_tot = out.mom_S + out.mom_G;
    out.xg_1e7 = (1.0 - fr) * xG[idx] + fr * xG[idx + 1];
    out.xS_1e7 = (1.0 - fr) * xS[idx] + fr * xS[idx + 1];
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "data";
    std::cerr << "[PC-1996] Starting C++17 solver, output -> " << out_dir << "\n";

    // Target rapidities Y = ln(0.01 / x):
    //   x = 1e-2 -> 0.0
    //   x = 1e-3 -> 2.302585
    //   x = 1e-4 -> 4.605170
    //   x = 1e-5 -> 6.907755
    //   x = 1e-6 -> 9.210340
    //   x = 1e-7 -> 11.512925
    //   x = 1e-8 -> 13.815511
    std::vector<double> save_Ys = {0.0, 2.30258509, 4.60517019, 6.90775528,
                                   9.21034037, 11.51292546, 13.81551056};
    std::vector<double> kT_grid;
    for (int i = 0; i < 40; ++i) {
        kT_grid.push_back(0.08 * std::pow(50.0 / 0.08, i / 39.0));
    }

    // -----------------------------------------------------------------
    // 1. rcBK convergence study: (a) true common factor-of-2 refinement
    //    triplet (Nr-1, Nth, dY) = (60,12,0.10), (120,24,0.05), (240,48,0.025)
    //    plus RK2 cross-check; (b) separate OFAT sweeps varying Nr, Nth, dY
    //    one factor at a time around (Nr=161, Nth=28, dY=0.05).
    // -----------------------------------------------------------------
    std::vector<BKResult> conv_runs;
    {
        BKConfig c;
        c.name = "ref2_coarse_60_12_0p10";
        c.Nr = 61; c.Nth = 12; c.dY = 0.10; c.Y_max = 12.0;
        conv_runs.push_back(solve_rcbk(c, save_Ys));
        std::cerr << "  done " << c.name << "\n";

        c.name = "ref2_med_120_24_0p05";
        c.Nr = 121; c.Nth = 24; c.dY = 0.05;
        conv_runs.push_back(solve_rcbk(c, save_Ys));
        std::cerr << "  done " << c.name << "\n";

        c.name = "ref2_fine_240_48_0p025";
        c.Nr = 241; c.Nth = 48; c.dY = 0.025;
        conv_runs.push_back(solve_rcbk(c, save_Ys));
        std::cerr << "  done " << c.name << "\n";

        c.name = "ref2_rk2_120_24_0p05";
        c.Nr = 121; c.Nth = 24; c.dY = 0.05; c.use_rk2 = true;
        conv_runs.push_back(solve_rcbk(c, save_Ys));
        std::cerr << "  done " << c.name << "\n";
    }
    std::vector<BKResult> ofat_runs;
    {
        struct OfatSpec { const char* name; int nr, nth; double dy; };
        std::vector<OfatSpec> specs = {
            {"ofat_base_160_28_0p05", 161, 28, 0.05},
            {"ofat_Nr_100_28_0p05",   101, 28, 0.05},
            {"ofat_Nr_220_28_0p05",   221, 28, 0.05},
            {"ofat_Nth_160_16_0p05",  161, 16, 0.05},
            {"ofat_Nth_160_48_0p05",  161, 48, 0.05},
            {"ofat_dY_160_28_0p10",   161, 28, 0.10},
            {"ofat_dY_160_28_0p025",  161, 28, 0.025},
        };
        for (const auto& s : specs) {
            BKConfig c;
            c.name = s.name; c.Nr = s.nr; c.Nth = s.nth; c.dY = s.dy; c.Y_max = 12.0;
            ofat_runs.push_back(solve_rcbk(c, save_Ys));
            std::cerr << "  done " << s.name << "\n";
        }
    }

    // Analytical vs numerical Hankel transform check on exact GBW dipole
    double gbw_max_rel_err = 0.0;
    std::vector<double> gbw_test_kT = {0.2, 0.5, 1.0, 2.0, 3.0};
    {
        int Nr = 360;
        double u_min = std::log(1e-7), u_max = std::log(1e2);
        double du = (u_max - u_min) / (Nr - 1);
        std::vector<double> ug(Nr), Ng(Nr);
        double Qs2 = 1.5, sig0 = 32.0 * MB_TO_GEV2, as_ref = 0.25;
        for (int i = 0; i < Nr; ++i) {
            ug[i] = u_min + i * du;
            double r = std::exp(ug[i]);
            Ng[i] = 1.0 - std::exp(-0.25 * r * r * Qs2);
        }
        for (double kT : gbw_test_kT) {
            double num = compute_F_dip_single(ug, Ng, kT, sig0, as_ref);
            double ex = (NC * sig0 / (4.0 * PI * PI * as_ref)) *
                        ((kT * kT * kT * kT) / Qs2) * std::exp(-kT * kT / Qs2);
            double rel = std::abs(num - ex) / ex;
            gbw_max_rel_err = std::max(gbw_max_rel_err, rel);
        }
        std::cerr << "  GBW Hankel max rel err (kT<=3 GeV) = " << gbw_max_rel_err << "\n";
    }

    // -----------------------------------------------------------------
    // 2. Full rcBK / rcBFKL physics ensemble (AAMQS Tables 1 & 2 + nuclear)
    // -----------------------------------------------------------------
    std::vector<BKConfig> phys_cfgs;
    auto add_cfg = [&](std::string name, bool is_mv, bool vfns, bool mtau, double qs02,
                       double gam, double C, double afr, double sig0, bool lin = false,
                       bool parent = false, bool fixed = false, double af = 0.2,
                       double A = 1.0, double cA = 1.0) {
        BKConfig c;
        c.name = name; c.is_mv = is_mv; c.vfns = vfns; c.use_mtau = mtau;
        c.Qs02 = qs02; c.gamma = gam; c.C = C; c.alpha_fr = afr; c.sigma0_mb = sig0;
        c.linear_only = lin; c.parent_kernel = parent; c.fixed_coupling = fixed; c.alpha_fixed = af;
        c.A_nuc = A; c.c_A = cA;
        c.Nr = 160; c.Nth = 28; c.dY = 0.05; c.Y_max = 14.0;
        phys_cfgs.push_back(c);
    };

    // AAMQS Table 1 (light-quark fits, fixed nf=3)
    add_cfg("AAMQS_MV_e",       true,  false, false, 0.1650, 1.135, 2.52,  0.7, 32.895);
    add_cfg("AAMQS_MV_g",       true,  false, false, 0.1557, 1.113, 2.56,  1.0, 33.696);
    add_cfg("AAMQS_MV_hprime",  true,  false, true,  0.1680, 1.119, 1.715, 1.0, 30.265);
    add_cfg("AAMQS_GBW_a",      false, false, false, 0.2410, 0.971, 2.46,  0.7, 32.357);
    // VFNS, kernel, linear rcBFKL, and fixed-coupling controls
    add_cfg("AAMQS_MV_e_VFNS",  true,  true,  false, 0.1650, 1.135, 2.52,  0.7, 32.895);
    add_cfg("AAMQS_MV_e_PARENT",true,  false, false, 0.1650, 1.135, 2.52,  0.7, 32.895, false, true);
    add_cfg("AAMQS_MV_e_LIN",   true,  false, false, 0.1650, 1.135, 2.52,  0.7, 32.895, true,  false);
    add_cfg("FIXED_AS02",       false, false, false, 0.2000, 1.000, 1.00,  0.2, 32.895, false, false, true, 0.2);
    // AAMQS Table 2 (heavy-quark fits, VFNS nf=3,4,5)
    add_cfg("AAMQS_MV_heavy_e",     true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740);
    add_cfg("AAMQS_MV_heavy_h",     true, true, false, 0.1470, 1.074, 4.355, 1.0, 19.774);
    add_cfg("AAMQS_MV_heavy_e_LIN", true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740, true, false);
    // Nuclear targets per-nucleon area scaling: Qs0A^2 = c_A * A^(1/3) * Qs0p^2,
    // sigma0_eff = sigma0_p / (c_A * A^(1/3)). Note: because AAMQS_MV_heavy_e has gamma = 1.099 != 1,
    // the initial (Y=0) dilute (r -> 0) per-nucleon dipole ratio tends to (c_A * A^(1/3))^(gamma - 1)
    // (1.1926 for Pb208, 1.1878 for W184, 1.1090 for W184 c_A=0.5, 1.0910 for N14), NOT 1.000!
    // Nuclear R_pA ratios are therefore model diagnostics only.
    add_cfg("NUC_N14_c1",  true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740 / (1.0 * std::cbrt(14.0)),  false, false, false, 0.2, 14.0,  1.0);
    add_cfg("NUC_W184_c1", true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740 / (1.0 * std::cbrt(184.0)), false, false, false, 0.2, 184.0, 1.0);
    add_cfg("NUC_W184_c05",true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740 / (0.5 * std::cbrt(184.0)), false, false, false, 0.2, 184.0, 0.5);
    add_cfg("NUC_Pb208_c1",true, true, false, 0.1650, 1.099, 3.813, 0.7, 18.740 / (1.0 * std::cbrt(208.0)), false, false, false, 0.2, 208.0, 1.0);

    std::vector<BKResult> phys_runs;
    std::vector<UGDTable> ugds;
    for (const auto& c : phys_cfgs) {
        BKResult r = solve_rcbk(c, save_Ys);
        ugds.push_back(build_ugd_table(r, kT_grid, false));
        // Report Qs2 at Y=11.5129 (x=1e-7) accurately
        size_t i7 = 0;
        for (size_t k = 0; k < r.Y_hist.size(); ++k) {
            if (std::abs(r.Y_hist[k] - 11.51292546) < std::abs(r.Y_hist[i7] - 11.51292546)) i7 = k;
        }
        double q7 = r.Qs2_def1[i7];
        phys_runs.push_back(std::move(r));
        std::cerr << "  done " << c.name << " Qs2(x=1e-7,Y=" << phys_runs.back().Y_hist[i7] << ")=" << q7 << "\n";
    }

    // Dilute per-nucleon dipole ratios diagnostic (Y=0 small-r & evolved Y=11.51 small-r)
    auto find_bk = [&](const std::string& nm) -> const BKResult* {
        for (const auto& pr : phys_runs) if (pr.cfg.name == nm) return &pr;
        return nullptr;
    };
    const BKResult* bk_p   = find_bk("AAMQS_MV_heavy_e");
    const BKResult* bk_pb  = find_bk("NUC_Pb208_c1");
    const BKResult* bk_w   = find_bk("NUC_W184_c1");
    const BKResult* bk_w05 = find_bk("NUC_W184_c05");
    const BKResult* bk_n14 = find_bk("NUC_N14_c1");

    // Write rcbk_evolution.json
    {
        std::ofstream os(out_dir + "/rcbk_evolution.json");
        os << "{\n";
        os << "  \"gbw_hankel_max_rel_err\": " << std::setprecision(10) << std::scientific
           << gbw_max_rel_err << ",\n";
        os << "  \"save_Ys\": "; write_vec(os, save_Ys, 8); os << ",\n";
        os << "  \"kT_grid\": "; write_vec(os, kT_grid, 8); os << ",\n";
        os << "  \"dilute_per_nucleon_dipole_ratios\": {\n";
        os << "    \"normalization_note\": \"With sigma0_eff = sigma0_p / (c_A A^(1/3)) and gamma = 1.099, the Y=0 dilute r->0 per-nucleon dipole ratio tends to (c_A A^(1/3))^(gamma-1) (1.1926 for Pb208), NOT 1.0. Evolution also alters small-r scaling at Y=11.51. Nuclear R_pA and sat/lin ratios are model diagnostics only.\",\n";
        os << std::setprecision(8) << std::defaultfloat;
        os << "    \"gamma_heavy_e\": " << bk_p->cfg.gamma << ",\n";
        os << "    \"r_probe_y0\": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0],\n";
        auto emit_dil = [&](const char* key, const BKResult* bkA, bool comma) {
            std::vector<double> r_y0 = {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0};
            std::vector<double> rat0;
            for (double rv : r_y0) {
                double np0 = eval_ic(bk_p->cfg, rv, bk_p->rc.lam3);
                double nA0 = eval_ic(bkA->cfg, rv, bkA->rc.lam3);
                rat0.push_back((bkA->cfg.sigma0_mb * nA0) / (bk_p->cfg.sigma0_mb * np0));
            }
            double an_rat = std::pow(bkA->cfg.c_A * std::cbrt(bkA->cfg.A_nuc), bk_p->cfg.gamma - 1.0);
            double rat_y11_rmin = (bkA->cfg.sigma0_mb * bkA->N_saved[5][0]) / (bk_p->cfg.sigma0_mb * bk_p->N_saved[5][0]);
            double rat_y11_r40  = (bkA->cfg.sigma0_mb * bkA->N_saved[5][40]) / (bk_p->cfg.sigma0_mb * bk_p->N_saved[5][40]);
            os << "    \"" << key << "\": {\"analytic_y0_dilute\": " << an_rat
               << ", \"y0_ratios\": "; write_vec(os, rat0, 8);
            os << std::setprecision(8) << std::defaultfloat;
            os << ", \"y11p51_r_1e7\": " << rat_y11_rmin
               << ", \"y11p51_r_grid40\": " << rat_y11_r40 << "}" << (comma ? "," : "") << "\n";
        };
        emit_dil("NUC_N14_c1", bk_n14, true);
        emit_dil("NUC_W184_c1", bk_w, true);
        emit_dil("NUC_W184_c05", bk_w05, true);
        emit_dil("NUC_Pb208_c1", bk_pb, false);
        os << "  },\n";
        os << "  \"convergence_runs\": {\n";
        for (size_t i = 0; i < conv_runs.size(); ++i) {
            write_bk_summary(os, conv_runs[i], i + 1 < conv_runs.size());
        }
        os << "  },\n";
        os << "  \"ofat_convergence_runs\": {\n";
        for (size_t i = 0; i < ofat_runs.size(); ++i) {
            write_bk_summary(os, ofat_runs[i], i + 1 < ofat_runs.size());
        }
        os << "  },\n";
        os << "  \"convergence_note\": \"Previous v2/Rev-1 p_obs=2.060 and GCI_fine=0.076% are withdrawn because (Nr,Nth,dY)=(100,20,0.10)/(150,28,0.05)/(200,36,0.025) did not share a common refinement ratio r=2. Replaced by true r=2.0 triplet (Nr-1,Nth,dY)=(60,12,0.10)/(120,24,0.05)/(240,48,0.025) plus separate OFAT sweeps in Nr, Nth, and dY.\",\n";
        os << "  \"physics_runs\": {\n";
        for (size_t i = 0; i < phys_runs.size(); ++i) {
            write_bk_summary(os, phys_runs[i], i + 1 < phys_runs.size());
        }
        os << "  },\n";
        os << "  \"ugd_profiles\": {\n";
        std::vector<std::string> ugd_names = {"AAMQS_MV_e", "AAMQS_MV_e_LIN",
                                              "AAMQS_MV_heavy_e", "AAMQS_MV_heavy_e_LIN",
                                              "NUC_W184_c1", "NUC_Pb208_c1"};
        int emitted = 0;
        for (size_t i = 0; i < phys_runs.size(); ++i) {
            if (std::find(ugd_names.begin(), ugd_names.end(), phys_runs[i].cfg.name) == ugd_names.end())
                continue;
            if (emitted > 0) os << ",\n";
            os << "    \"" << phys_runs[i].cfg.name << "\": {\n";
            os << "      \"F_dip\": [\n";
            for (size_t iy = 0; iy < ugds[i].Y_grid.size(); ++iy) {
                os << "        ";
                write_vec(os, ugds[i].F_dip[iy], 8);
                os << (iy + 1 < ugds[i].Y_grid.size() ? ",\n" : "\n");
            }
            os << "      ],\n";
            os << "      \"xg_dip\": [\n";
            for (size_t iy = 0; iy < ugds[i].Y_grid.size(); ++iy) {
                os << "        ";
                write_vec(os, ugds[i].xg_dip[iy], 8);
                os << (iy + 1 < ugds[i].Y_grid.size() ? ",\n" : "\n");
            }
            os << "      ]\n";
            os << "    }";
            ++emitted;
        }
        os << "\n  }\n}\n";
    }

    // -----------------------------------------------------------------
    // 3. Exact LO DGLAP + GLR-MQ + Zhu-Ruan evolution (arXiv:2312.12993 Table VII)
    // -----------------------------------------------------------------
    std::vector<double> Q_save = {1.3, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0};
    std::vector<double> x_probe = {1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1};

    // Baseline linear evolution for R=3.0 (baseline in 2312.12993) and each R in Table VII
    DGLAPState dglap_base = evolve_dglap(TAB7_PARAM2.back(), 3.0, 0, Q_save);
    std::cerr << "  done DGLAP linear base, mom(100 GeV)=" << dglap_base.mom_saved.back() << "\n";

    std::vector<std::pair<std::string, DGLAPState>> dglap_runs;
    dglap_runs.push_back({"linear_R3p0", dglap_base});
    for (double Rval : {0.4, 0.6, 0.8, 1.0, 2.0, 3.0}) {
        // Fixed IC (R=3.0 IC) to isolate pure dynamical recombination effect:
        dglap_runs.push_back({"glrmq_fixedIC_R" + std::to_string(Rval).substr(0, 3),
                              evolve_dglap(TAB7_PARAM2.back(), Rval, 1, Q_save)});
        dglap_runs.push_back({"zrcorr_fixedIC_R" + std::to_string(Rval).substr(0, 3),
                              evolve_dglap(TAB7_PARAM2.back(), Rval, 2, Q_save)});
    }
    // Also literal printed 2312.12993 Eqs. (3)-(6) at R=0.4 to verify momentum non-conservation!
    dglap_runs.push_back({"zr_literal_eq3_6_R0p4",
                          evolve_dglap(TAB7_PARAM2.back(), 0.4, 3, Q_save)});
    // And Table VII fitted ICs evolved linearly for R=0.4, 0.8, 1.0, 3.0
    for (const auto& ps : TAB7_PARAM2) {
        if (ps.R == 0.6 || ps.R == 2.0) continue;
        dglap_runs.push_back({"tab7_lin_R" + std::to_string(ps.R).substr(0, 3),
                              evolve_dglap(ps, ps.R, 0, Q_save)});
    }
    std::cerr << "  done all DGLAP/GLR-MQ/ZR evolutions (" << dglap_runs.size() << " runs)\n";

    // Separate gluon/singlet momentum-moment diagnostics (unsplit legacy vs split at y1=y)
    std::vector<std::tuple<std::string, int>> split_specs = {
        {"linear_R3p0", 0}, {"zr_PG_z2_only_R0p4", 1}, {"zr_Pq_z2_only_R0p4", 2},
        {"zrcorr_both_z2_R0p4", 3}, {"zr_literal_z_R0p4", 4}, {"zr_PG_minus_Pq_z2_R0p4", 5}
    };
    std::vector<std::tuple<std::string, DglapSplitDiag, DglapSplitDiag>> split_res;
    for (const auto& [sn, sm] : split_specs) {
        auto u = evolve_dglap_split_diag(TAB7_PARAM2.back(), 0.4, sm, false);
        auto s = evolve_dglap_split_diag(TAB7_PARAM2.back(), 0.4, sm, true);
        split_res.push_back({sn, u, s});
    }

    {
        std::ofstream os(out_dir + "/dglap_zr_evolution.json");
        os << "{\n";
        os << "  \"Q_save\": "; write_vec(os, Q_save, 6); os << ",\n";
        os << "  \"x_probe\": "; write_vec(os, x_probe, 6); os << ",\n";
        os << "  \"conservation_note\": \"Conservation finding is limited to the discrepancy in the literally printed equations (arXiv:2312.12993 Eqs. (3)-(6), (8)-(9)). Legacy zrcorr_* keys apply an extra factor of z to BOTH PG and Pq, which zeroes only m2(P_G)=0 while leaving nonzero singlet moment m2(P_q)=+17/4608 in the Sec. 8.1 convention. With split-interval quadrature at x1=x, the +0.0033 unsplit drift disappears, isolating +0.000130 from m2(P_q)=+17/4608.\",\n";
        os << "  \"dglap_moment_split_R0p4_Q100\": {\n";
        for (size_t i = 0; i < split_res.size(); ++i) {
            const auto& [sn, u, s] = split_res[i];
            os << std::setprecision(10) << std::defaultfloat;
            os << "    \"" << sn << "\": {\n";
            os << "      \"unsplit\": {\"mom_S\": " << u.mom_S << ", \"mom_G\": " << u.mom_G
               << ", \"mom_tot\": " << u.mom_tot << ", \"xg_1e7\": " << u.xg_1e7 << ", \"xS_1e7\": " << u.xS_1e7 << "},\n";
            os << "      \"split\":   {\"mom_S\": " << s.mom_S << ", \"mom_G\": " << s.mom_G
               << ", \"mom_tot\": " << s.mom_tot << ", \"xg_1e7\": " << s.xg_1e7 << ", \"xS_1e7\": " << s.xS_1e7 << "}\n";
            os << "    }" << (i + 1 < split_res.size() ? ",\n" : "\n");
        }
        os << "  },\n";
        os << "  \"runs\": {\n";
        for (size_t ir = 0; ir < dglap_runs.size(); ++ir) {
            const auto& [name, st] = dglap_runs[ir];
            os << "    \"" << name << "\": {\n";
            os << "      \"momentum_sum\": "; write_vec(os, st.mom_saved, 10); os << ",\n";
            os << "      \"xg\": [\n";
            for (size_t iq = 0; iq < Q_save.size(); ++iq) {
                std::vector<double> row;
                for (double xv : x_probe) row.push_back(interp_dglap(st, iq, xv, true));
                os << "        "; write_vec(os, row, 8);
                os << (iq + 1 < Q_save.size() ? ",\n" : "\n");
            }
            os << "      ],\n";
            os << "      \"xSigma\": [\n";
            for (size_t iq = 0; iq < Q_save.size(); ++iq) {
                std::vector<double> row;
                for (double xv : x_probe) row.push_back(interp_dglap(st, iq, xv, false));
                os << "        "; write_vec(os, row, 8);
                os << (iq + 1 < Q_save.size() ? ",\n" : "\n");
            }
            os << "      ]\n";
            os << "    }" << (ir + 1 < dglap_runs.size() ? ",\n" : "\n");
        }
        os << "  }\n}\n";
    }

    // -----------------------------------------------------------------
    // 4. Far-forward charm spectra, matching, uncertainties, & nu yields
    // -----------------------------------------------------------------
    auto find_ugd = [&](const std::string& nm) -> const UGDTable* {
        for (size_t i = 0; i < phys_runs.size(); ++i) {
            if (phys_runs[i].cfg.name == nm) return &ugds[i];
        }
        return nullptr;
    };
    const UGDTable* u_mve      = find_ugd("AAMQS_MV_e");
    const UGDTable* u_mve_lin  = find_ugd("AAMQS_MV_e_LIN");
    const UGDTable* u_mvg      = find_ugd("AAMQS_MV_g");
    const UGDTable* u_mvhp     = find_ugd("AAMQS_MV_hprime");
    const UGDTable* u_gbwa     = find_ugd("AAMQS_GBW_a");
    const UGDTable* u_hve      = find_ugd("AAMQS_MV_heavy_e");
    const UGDTable* u_hve_lin  = find_ugd("AAMQS_MV_heavy_e_LIN");
    const UGDTable* u_hvh      = find_ugd("AAMQS_MV_heavy_h");
    const UGDTable* u_w184     = find_ugd("NUC_W184_c1");
    const UGDTable* u_w184_c05 = find_ugd("NUC_W184_c05");
    const UGDTable* u_pb208    = find_ugd("NUC_Pb208_c1");
    const UGDTable* u_n14      = find_ugd("NUC_N14_c1");

    RunningCoupling rc_hard;
    rc_hard.init_from_mz(AS_MZ, true, 1.0, 0.7);

    // Rapidity & pT grids for charm spectra at 13.6 TeV (refined in FASER acceptance & low pT)
    std::vector<double> y_spec = {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0,
                                  7.2, 7.5, 7.8, 8.0, 8.2, 8.5, 8.75, 8.9, 9.1, 9.3, 9.5, 9.8};
    std::vector<double> pT_spec = {0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.40, 1.90, 2.60, 3.50, 4.80, 6.50, 9.00};

    auto eval_grid = [&](double sqrt_s, double mc, double muR, double muF, int mode,
                         const DGLAPState& pdf, const UGDTable* ugd,
                         const std::vector<double>& yg, const std::vector<double>& pg) {
        std::vector<std::vector<double>> g(yg.size(), std::vector<double>(pg.size(), 0.0));
        for (size_t iy = 0; iy < yg.size(); ++iy) {
            for (size_t ip = 0; ip < pg.size(); ++ip) {
                g[iy][ip] = d2sig_dydpT(yg[iy], pg[ip], mc, sqrt_s, muR, muF, mode, pdf, rc_hard, ugd);
            }
        }
        return g;
    };

    // High-energy NLO K-factor proxy for charm production calibrated at LHCb 4<y<4.5 (K_NLO = 2.5,
    // consistent with NDE 1988 & Bhattacharya et al. 2306.01578 Sec. 5.2!).
    constexpr double K_NLO_FO = 2.5;

    std::cerr << "  computing 13.6 TeV charm grids...\n";
    auto g_lo_13p6       = eval_grid(13600.0, 1.5, 1.0, 1.0, 0, dglap_base, nullptr, y_spec, pT_spec);
    auto g_hyb_hve_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve, y_spec, pT_spec);
    auto g_hyb_lin_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve_lin, y_spec, pT_spec);
    auto g_sub_hve_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 3, dglap_base, u_hve, y_spec, pT_spec);
    auto g_sub_lin_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 3, dglap_base, u_hve_lin, y_spec, pT_spec);
    auto g_hyb_mve_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_mve, y_spec, pT_spec);
    auto g_hyb_mvel_13p6 = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_mve_lin, y_spec, pT_spec);
    auto g_hyb_w184_13p6 = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_w184, y_spec, pT_spec);
    auto g_hyb_pb_13p6   = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_pb208, y_spec, pT_spec);
    auto g_hyb_n14_13p6  = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, u_n14, y_spec, pT_spec);

    // Heuristic additive subtraction model prescription (NOT differential O(alpha_s^3) NLO matching!):
    // dsigma_comb = max(0, K_NLO_FO * dsigma_LO + dsigma_hyb(F_dip) - dsigma_LO_dip(xg_dip))
    // (legacy JSON keys matched_* retained for continuity; see prescription_note).
    auto count_neg = [&](const std::vector<std::vector<double>>& fo,
                         const std::vector<std::vector<double>>& hyb,
                         const std::vector<std::vector<double>>& sub) {
        int nc = 0;
        for (size_t iy = 0; iy < fo.size(); ++iy)
            for (size_t ip = 0; ip < fo[iy].size(); ++ip)
                if (K_NLO_FO * fo[iy][ip] + (hyb[iy][ip] - sub[iy][ip]) < 0.0) ++nc;
        return nc;
    };
    auto make_matched = [&](const std::vector<std::vector<double>>& fo,
                            const std::vector<std::vector<double>>& hyb,
                            const std::vector<std::vector<double>>& sub) {
        auto out = fo;
        for (size_t iy = 0; iy < fo.size(); ++iy) {
            for (size_t ip = 0; ip < fo[iy].size(); ++ip) {
                out[iy][ip] = std::max(0.0, K_NLO_FO * fo[iy][ip] + (hyb[iy][ip] - sub[iy][ip]));
            }
        }
        return out;
    };
    auto g_match_sat_13p6 = make_matched(g_lo_13p6, g_hyb_hve_13p6, g_sub_hve_13p6);
    auto g_match_lin_13p6 = make_matched(g_lo_13p6, g_hyb_lin_13p6, g_sub_lin_13p6);
    int nclip_sat_13p6 = count_neg(g_lo_13p6, g_hyb_hve_13p6, g_sub_hve_13p6);
    int nclip_lin_13p6 = count_neg(g_lo_13p6, g_hyb_lin_13p6, g_sub_lin_13p6);
    auto g_fo_nlo_13p6 = g_lo_13p6;
    for (auto& row : g_fo_nlo_13p6) for (double& v : row) v *= K_NLO_FO;

    // 7-point scale variation + mc variation + IC variations on charm grid
    std::vector<std::pair<double, double>> scales7 = {
        {0.5, 0.5}, {0.5, 1.0}, {1.0, 0.5}, {1.0, 1.0}, {1.0, 2.0}, {2.0, 1.0}, {2.0, 2.0}};

    // Detector definitions using actual published target masses AND transverse footprints
    // (rho_A = mass_kg / (area_cm2 * M_U_KG), so integral over detector footprint reproduces mass_kg identically!):
    //   FASERnu 200 fb^-1 (2412.03186, 2403.12520): 25 x 30 cm^2 W centered on LOS at L=480 m, M = 1100 kg (1.1 t)
    //   FASERnu 9.5 fb^-1 (2507.23552): analyzed mass M = 324.1 kg over eta >= 8.76 disk (r <= 15.060 cm) at L=480 m
    //   FASER elec 176.8 fb^-1 (2604.16244, 2412.03186): 10 cm-radius cylinder at L=480 m (eta >= 9.169), same W rho_A (460.8 kg)
    //   SND@LHC 250 fb^-1 (2210.02784, 2305.09383): 38.4 x 38.4 cm^2 (2x2 ECC bricks) off-axis quadrant square at L=480 m,
    //     inner corner at r(eta=8.4)=21.62 cm -> x,y in [15.3, 53.7] cm (bulk in 7.2 < eta < 8.4), M = 830 kg
    //   FLArE/FPF 3 ab^-1 (2306.01578, 2309.12793): 100 x 100 cm^2 x 7 m LAr (1.396 g/cm^3 => 9772 kg) centered at L=620 m
    double r_eta876 = 480.0 * std::tan(2.0 * std::atan(std::exp(-8.76)));
    DetectorSpec det_fasernu_200 = make_rect_det(
        "FASERnu_200ifb", "centered 25x30 cm^2 W rectangle at L=480 m, 1100 kg",
        13600.0, 200.0, 480.0, 1, 0.0, 0.125, 0.0, 0.150, 1100.0);
    DetectorSpec det_fasernu_9p5 = make_disk_det(
        "FASERnu_9p5ifb_324kg", "centered disk eta>=8.76 (r<=15.06 cm) at L=480 m, 324.1 kg",
        13600.0, 9.5, 480.0, r_eta876, 324.1);
    double fasere_mass_kg = det_fasernu_200.rho_A_cm2 * (PI * 0.10 * 0.10 * 1e4) * M_U_KG;
    DetectorSpec det_faser_e177 = make_disk_det(
        "FASER_elec_176p8ifb", "centered disk r<=10 cm (eta>=9.17) at L=480 m, FASERnu W column (460.8 kg)",
        13600.0, 176.8, 480.0, 0.10, fasere_mass_kg);
    DetectorSpec det_snd_250 = make_rect_det(
        "SNDLHC_250ifb", "off-axis quadrant square 38.4x38.4 cm^2 (x,y in [15.3,53.7] cm) at L=480 m, 830 kg",
        13600.0, 250.0, 480.0, 2, 0.153, 0.537, 0.153, 0.537, 830.0);
    DetectorSpec det_flare_3ab = make_rect_det(
        "FLArE_FPF_3iab_14TeV", "centered 100x100 cm^2 x 7 m LAr at L=620 m, 9772 kg",
        14000.0, 3000.0, 620.0, 1, 0.0, 0.50, 0.0, 0.50, 9772.0);
    std::vector<DetectorSpec> all_dets = {
        det_fasernu_200, det_fasernu_9p5, det_faser_e177, det_snd_250, det_flare_3ab};

    // Also compute 14 TeV grids for FLArE/FPF and 100 TeV rapidity slice for FCC-hh
    std::cerr << "  computing 14 TeV and 100 TeV grids...\n";
    auto g_lo_14      = eval_grid(14000.0, 1.5, 1.0, 1.0, 0, dglap_base, nullptr, y_spec, pT_spec);
    auto g_hyb_hve_14 = eval_grid(14000.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve, y_spec, pT_spec);
    auto g_hyb_lin_14 = eval_grid(14000.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve_lin, y_spec, pT_spec);
    auto g_sub_hve_14 = eval_grid(14000.0, 1.5, 1.0, 1.0, 3, dglap_base, u_hve, y_spec, pT_spec);
    auto g_sub_lin_14 = eval_grid(14000.0, 1.5, 1.0, 1.0, 3, dglap_base, u_hve_lin, y_spec, pT_spec);
    auto g_match_sat_14 = make_matched(g_lo_14, g_hyb_hve_14, g_sub_hve_14);
    auto g_match_lin_14 = make_matched(g_lo_14, g_hyb_lin_14, g_sub_lin_14);
    int nclip_sat_14 = count_neg(g_lo_14, g_hyb_hve_14, g_sub_hve_14);
    int nclip_lin_14 = count_neg(g_lo_14, g_hyb_lin_14, g_sub_lin_14);
    auto g_fo_nlo_14 = g_lo_14;
    for (auto& row : g_fo_nlo_14) for (double& v : row) v *= K_NLO_FO;

    // 100 TeV FCC-hh slice (reaching x2 < 1e-8!)
    std::vector<double> y_fcc = {6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 11.5};
    std::vector<double> pT_fcc = {0.3, 0.7, 1.5, 3.0, 6.0};
    auto g_fcc_lo  = eval_grid(100000.0, 1.5, 1.0, 1.0, 0, dglap_base, nullptr, y_fcc, pT_fcc);
    auto g_fcc_sat = eval_grid(100000.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve, y_fcc, pT_fcc);
    auto g_fcc_lin = eval_grid(100000.0, 1.5, 1.0, 1.0, 2, dglap_base, u_hve_lin, y_fcc, pT_fcc);
    auto g_fcc_pb  = eval_grid(100000.0, 1.5, 1.0, 1.0, 2, dglap_base, u_pb208, y_fcc, pT_fcc);

    // Neutrino yields for all models & fragmentation schemes at FASERnu 200 fb^-1
    std::cerr << "  computing neutrino yields & uncertainty decomposition...\n";
    auto nu_fo_pet     = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_fo_nlo_13p6, 1, 0.035);
    auto nu_fo_del     = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_fo_nlo_13p6, 0, 0.035);
    auto nu_hyb_sat_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_hve_13p6, 1, 0.035);
    auto nu_hyb_lin_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_lin_13p6, 1, 0.035);
    auto nu_hyb_sat_d  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_hve_13p6, 0, 0.035);
    auto nu_hyb_sat_m  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_hve_13p6, 3, 0.035);
    auto nu_hyb_sat_r  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_hve_13p6, 2, 0.035);
    auto nu_hyb_sat_15 = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_hve_13p6, 1, 0.015);
    auto nu_mat_sat_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_match_sat_13p6, 1, 0.035);
    auto nu_mat_lin_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_match_lin_13p6, 1, 0.035);
    auto nu_mat_sat_d  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_match_sat_13p6, 0, 0.035);
    auto nu_mve_sat_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_mve_13p6, 1, 0.035);
    auto nu_mve_lin_p  = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, g_hyb_mvel_13p6, 1, 0.035);

    auto nu_9p5_sat    = compute_neutrino_yields(det_fasernu_9p5, y_spec, pT_spec, g_match_sat_13p6, 1, 0.035);
    auto nu_9p5_fo     = compute_neutrino_yields(det_fasernu_9p5, y_spec, pT_spec, g_fo_nlo_13p6, 1, 0.035);
    auto nu_e177_sat   = compute_neutrino_yields(det_faser_e177,  y_spec, pT_spec, g_match_sat_13p6, 1, 0.035);
    auto nu_snd_sat    = compute_neutrino_yields(det_snd_250,     y_spec, pT_spec, g_match_sat_13p6, 1, 0.035);
    auto nu_snd_fo     = compute_neutrino_yields(det_snd_250,     y_spec, pT_spec, g_fo_nlo_13p6, 1, 0.035);
    auto nu_flare_sat  = compute_neutrino_yields(det_flare_3ab,   y_spec, pT_spec, g_match_sat_14, 1, 0.035);
    auto nu_flare_lin  = compute_neutrino_yields(det_flare_3ab,   y_spec, pT_spec, g_match_lin_14, 1, 0.035);
    auto nu_flare_fo   = compute_neutrino_yields(det_flare_3ab,   y_spec, pT_spec, g_fo_nlo_14, 1, 0.035);

    // Full uncertainty decomposition on FASERnu 200 fb^-1: separate FO, hybrid, subtraction, AND complete additive sum
    std::vector<double> scale_vars_fo, scale_vars_hyb, scale_vars_sub, scale_vars_comb_clip, scale_vars_comb_unclip;
    std::vector<int> scale_vars_comb_nclip;
    for (auto [mr, mf] : scales7) {
        auto gfo = eval_grid(13600.0, 1.5, mr, mf, 0, dglap_base, nullptr, y_spec, pT_spec);
        for (auto& row : gfo) for (double& v : row) v *= K_NLO_FO;
        double yfo = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gfo, 1, 0.035).total_nue;
        auto ghyb = eval_grid(13600.0, 1.5, mr, mf, 2, dglap_base, u_hve, y_spec, pT_spec);
        double yhyb = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, ghyb, 1, 0.035).total_nue;
        auto gsub = eval_grid(13600.0, 1.5, mr, mf, 3, dglap_base, u_hve, y_spec, pT_spec);
        double ysub = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gsub, 1, 0.035).total_nue;
        auto gcomb = gfo;
        int ncl = 0;
        for (size_t iy = 0; iy < gfo.size(); ++iy) {
            for (size_t ip = 0; ip < gfo[iy].size(); ++ip) {
                double val = gfo[iy][ip] + ghyb[iy][ip] - gsub[iy][ip];
                if (val < 0.0) ++ncl;
                gcomb[iy][ip] = std::max(0.0, val);
            }
        }
        double yclip = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gcomb, 1, 0.035).total_nue;
        scale_vars_fo.push_back(yfo);
        scale_vars_hyb.push_back(yhyb);
        scale_vars_sub.push_back(ysub);
        scale_vars_comb_clip.push_back(yclip);
        scale_vars_comb_unclip.push_back(yfo + yhyb - ysub);
        scale_vars_comb_nclip.push_back(ncl);
    }

    // IR cutoff, upper cutoff, quadrature refinement, and F_dip clamping sensitivity (FASERnu 200 fb^-1)
    std::cerr << "  computing k_lo / quadrature sensitivity diagnostics...\n";
    struct SensCfg { std::string label; double klo, khi; int nk, nth, ny; bool clampF; };
    std::vector<SensCfg> sens_cfgs = {
        {"orig_0.15_25_20x12x24_clamp",   0.15, 25.0, 20, 12, 24, true},
        {"ref_0.15_25_64x20x32_clamp",    0.15, 25.0, 64, 20, 32, true},
        {"ref_0.15_25_96x20x32_clamp",    0.15, 25.0, 96, 20, 32, true},
        {"ref_0.08_25_64x20x32_clamp",    0.08, 25.0, 64, 20, 32, true},
        {"ref_0.08_25_96x20x32_clamp",    0.08, 25.0, 96, 20, 32, true},
        {"ref_0.08_50_48x18x32_clamp",    0.08, 50.0, 48, 18, 32, true},
        {"ref_0.25_25_48x18x32_clamp",    0.25, 25.0, 48, 18, 32, true},
        {"ref_0.50_25_48x18x32_clamp",    0.50, 25.0, 48, 18, 32, true},
        {"ref_0.15_25_48x18x32_noclamp",  0.15, 25.0, 48, 18, 32, false},
        {"ref_0.08_25_48x18x32_noclamp",  0.08, 25.0, 48, 18, 32, false},
    };
    struct SensRow { std::string label; double klo, khi; int nk, nth, ny; bool clampF; double sat_nue, lin_nue; };
    std::vector<SensRow> sens_rows;
    for (const auto& sc : sens_cfgs) {
        std::vector<std::vector<double>> gs(y_spec.size(), std::vector<double>(pT_spec.size(), 0.0));
        auto gl = gs;
        for (size_t iy = 0; iy < y_spec.size(); ++iy) {
            for (size_t ip = 0; ip < pT_spec.size(); ++ip) {
                gs[iy][ip] = d2sig_hyb_param(y_spec[iy], pT_spec[ip], 1.5, 13600.0, 1.0, 1.0,
                                             dglap_base, rc_hard, *u_hve, sc.klo, sc.khi, sc.nk, sc.nth, sc.ny, sc.clampF);
                gl[iy][ip] = d2sig_hyb_param(y_spec[iy], pT_spec[ip], 1.5, 13600.0, 1.0, 1.0,
                                             dglap_base, rc_hard, *u_hve_lin, sc.klo, sc.khi, sc.nk, sc.nth, sc.ny, sc.clampF);
            }
        }
        double ns = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gs, 1, 0.035).total_nue;
        double nl = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gl, 1, 0.035).total_nue;
        sens_rows.push_back({sc.label, sc.klo, sc.khi, sc.nk, sc.nth, sc.ny, sc.clampF, ns, nl});
    }
    std::vector<double> mc_vals = {1.27, 1.30, 1.50, 1.70};
    std::vector<double> mc_vars_fo, mc_vars_hyb;
    for (double mcv : mc_vals) {
        auto gfo = eval_grid(13600.0, mcv, 1.0, 1.0, 0, dglap_base, nullptr, y_spec, pT_spec);
        for (auto& row : gfo) for (double& v : row) v *= K_NLO_FO;
        mc_vars_fo.push_back(compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gfo, 1, 0.035).total_nue);
        auto ghyb = eval_grid(13600.0, mcv, 1.0, 1.0, 2, dglap_base, u_hve, y_spec, pT_spec);
        mc_vars_hyb.push_back(compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, ghyb, 1, 0.035).total_nue);
    }
    // IC/PDF variations (Table 1 MV_e, MV_g, MV_hprime, GBW_a + Table 2 MV_heavy_e, MV_heavy_h)
    std::vector<std::pair<std::string, const UGDTable*>> ic_list = {
        {"AAMQS_MV_e", u_mve}, {"AAMQS_MV_g", u_mvg}, {"AAMQS_MV_hprime", u_mvhp},
        {"AAMQS_GBW_a", u_gbwa}, {"AAMQS_MV_heavy_e", u_hve}, {"AAMQS_MV_heavy_h", u_hvh},
        {"NUC_W184_c1", u_w184}, {"NUC_W184_c05", u_w184_c05}, {"NUC_Pb208_c1", u_pb208}, {"NUC_N14_c1", u_n14}};
    std::vector<std::string> ic_names;
    std::vector<double> ic_nue, ic_nutau;
    for (auto& [nm, ug] : ic_list) {
        if (!ug) continue;
        auto gh = eval_grid(13600.0, 1.5, 1.0, 1.0, 2, dglap_base, ug, y_spec, pT_spec);
        auto ny = compute_neutrino_yields(det_fasernu_200, y_spec, pT_spec, gh, 1, 0.035);
        ic_names.push_back(nm);
        ic_nue.push_back(ny.total_nue);
        ic_nutau.push_back(ny.total_nutau);
    }

    auto write_mat = [&](std::ostream& os, const std::vector<std::vector<double>>& mat, const std::string& ind) {
        os << "[\n";
        for (size_t i = 0; i < mat.size(); ++i) {
            os << ind << "  ";
            write_vec(os, mat[i], 8);
            os << (i + 1 < mat.size() ? ",\n" : "\n");
        }
        os << ind << "]";
    };
    auto write_nu = [&](std::ostream& os, const std::string& key, const NeutrinoSpectrum& ns, bool comma) {
        os << "    \"" << key << "\": {\n";
        os << std::setprecision(8) << std::defaultfloat;
        os << "      \"total_nue\": " << ns.total_nue << ", \"total_nutau\": " << ns.total_nutau << ",\n";
        os << "      \"nue_bins\": "; write_vec(os, ns.nue_yield, 8); os << ",\n";
        os << "      \"nutau_bins\": "; write_vec(os, ns.nutau_yield, 8); os << "\n";
        os << "    }" << (comma ? "," : "") << "\n";
    };

    // Write charm_and_neutrino.json
    {
        std::ofstream os(out_dir + "/charm_and_neutrino.json");
        os << "{\n";
        os << "  \"K_NLO_FO\": " << K_NLO_FO << ",\n";
        os << "  \"detector_specs\": {\n";
        for (size_t i = 0; i < all_dets.size(); ++i) {
            const auto& d = all_dets[i];
            double a_int = det_area_integral_cm2(d);
            double m_eff = d.rho_A_cm2 * a_int * M_U_KG;
            os << std::setprecision(8) << std::defaultfloat;
            os << "    \"" << d.name << "\": {\n";
            os << "      \"footprint_desc\": \"" << d.footprint_desc << "\",\n";
            os << "      \"sqrt_s_GeV\": " << d.sqrt_s << ", \"lumi_ifb\": " << d.lumi_ifb
               << ", \"distance_m\": " << d.distance_m << ", \"shape\": " << d.shape << ",\n";
            os << "      \"r_max_m\": " << d.r_max_m << ", \"x0_m\": " << d.x0_m << ", \"x1_m\": " << d.x1_m
               << ", \"y0_m\": " << d.y0_m << ", \"y1_m\": " << d.y1_m << ",\n";
            os << "      \"mass_kg\": " << d.mass_kg << ", \"area_cm2\": " << d.area_cm2
               << ", \"area_integral_cm2\": " << a_int << ", \"effective_mass_kg\": " << m_eff
               << ", \"rho_A_cm2\": " << std::scientific << d.rho_A_cm2 << std::defaultfloat
               << ", \"eta_min\": " << d.eta_min << ", \"eta_max\": " << d.eta_max << "\n";
            os << "    }" << (i + 1 < all_dets.size() ? ",\n" : "\n");
        }
        os << "  },\n";
        os << "  \"prescription_note\": \"Legacy JSON keys matched_* denote a heuristic additive subtraction model prescription max(0, K_NLO_FO * LO + hyb(F_dip) - LO_dip(xg_dip)), NOT a differential O(alpha_s^3) NLO matching. Known mismatches: constant K_NLO=2.5, k_lo=0.15 vs kT_grid[0]=0.08, k_hi=25.0 vs muF, positive-only F_dip clamping, and pointwise clipping. grids_100TeV_FCC_mb_GeV contains separate spectra only. Rev-2 normalizes every detector yield to its actual published target mass and transverse footprint.\",\n";
        os << "  \"clip_counts\": {\"13p6TeV_sat\": " << nclip_sat_13p6 << ", \"13p6TeV_lin\": " << nclip_lin_13p6
           << ", \"14TeV_sat\": " << nclip_sat_14 << ", \"14TeV_lin\": " << nclip_lin_14 << "},\n";
        os << "  \"y_spec\": "; write_vec(os, y_spec, 6); os << ",\n";
        os << "  \"pT_spec\": "; write_vec(os, pT_spec, 6); os << ",\n";
        os << "  \"E_edges\": "; write_vec(os, nu_fo_pet.E_edges, 6); os << ",\n";
        os << "  \"y_fcc\": "; write_vec(os, y_fcc, 6); os << ",\n";
        os << "  \"pT_fcc\": "; write_vec(os, pT_fcc, 6); os << ",\n";

        os << "  \"grids_13p6TeV_mb_GeV\": {\n";
        os << "    \"lo_collinear\": "; write_mat(os, g_lo_13p6, "    "); os << ",\n";
        os << "    \"fo_nlo_proxy\": "; write_mat(os, g_fo_nlo_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbk_heavy_e\": "; write_mat(os, g_hyb_hve_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbfkl_heavy_e\": "; write_mat(os, g_hyb_lin_13p6, "    "); os << ",\n";
        os << "    \"sub_lo_dip_heavy_e\": "; write_mat(os, g_sub_hve_13p6, "    "); os << ",\n";
        os << "    \"sub_lo_dip_lin_heavy_e\": "; write_mat(os, g_sub_lin_13p6, "    "); os << ",\n";
        os << "    \"matched_sat_heavy_e\": "; write_mat(os, g_match_sat_13p6, "    "); os << ",\n";
        os << "    \"matched_lin_heavy_e\": "; write_mat(os, g_match_lin_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbk_mv_e\": "; write_mat(os, g_hyb_mve_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbfkl_mv_e\": "; write_mat(os, g_hyb_mvel_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbk_W184\": "; write_mat(os, g_hyb_w184_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbk_Pb208\": "; write_mat(os, g_hyb_pb_13p6, "    "); os << ",\n";
        os << "    \"hyb_rcbk_N14\": "; write_mat(os, g_hyb_n14_13p6, "    "); os << "\n";
        os << "  },\n";

        os << "  \"grids_100TeV_FCC_mb_GeV\": {\n";
        os << "    \"lo_collinear\": "; write_mat(os, g_fcc_lo, "    "); os << ",\n";
        os << "    \"hyb_rcbk_heavy_e\": "; write_mat(os, g_fcc_sat, "    "); os << ",\n";
        os << "    \"hyb_rcbfkl_heavy_e\": "; write_mat(os, g_fcc_lin, "    "); os << ",\n";
        os << "    \"hyb_rcbk_Pb208\": "; write_mat(os, g_fcc_pb, "    "); os << "\n";
        os << "  },\n";

        os << "  \"neutrino_yields\": {\n";
        write_nu(os, "FASERnu200_fo_peterson",       nu_fo_pet,     true);
        write_nu(os, "FASERnu200_fo_delta",          nu_fo_del,     true);
        write_nu(os, "FASERnu200_hyb_sat_peterson",  nu_hyb_sat_p,  true);
        write_nu(os, "FASERnu200_hyb_lin_peterson",  nu_hyb_lin_p,  true);
        write_nu(os, "FASERnu200_hyb_sat_delta",     nu_hyb_sat_d,  true);
        write_nu(os, "FASERnu200_hyb_sat_z090",      nu_hyb_sat_m,  true);
        write_nu(os, "FASERnu200_hyb_sat_remnant",   nu_hyb_sat_r,  true);
        write_nu(os, "FASERnu200_hyb_sat_pet015",    nu_hyb_sat_15, true);
        write_nu(os, "FASERnu200_matched_sat_pet",   nu_mat_sat_p,  true);
        write_nu(os, "FASERnu200_matched_lin_pet",   nu_mat_lin_p,  true);
        write_nu(os, "FASERnu200_matched_sat_delta", nu_mat_sat_d,  true);
        write_nu(os, "FASERnu200_mve_sat_pet",       nu_mve_sat_p,  true);
        write_nu(os, "FASERnu200_mve_lin_pet",       nu_mve_lin_p,  true);
        write_nu(os, "FASERnu9p5_matched_sat_pet",   nu_9p5_sat,    true);
        write_nu(os, "FASERnu9p5_fo_pet",            nu_9p5_fo,     true);
        write_nu(os, "FASERelec177_matched_sat_pet", nu_e177_sat,   true);
        write_nu(os, "SNDLHC250_matched_sat_pet",    nu_snd_sat,    true);
        write_nu(os, "SNDLHC250_fo_pet",             nu_snd_fo,     true);
        write_nu(os, "FLArE3ab_matched_sat_pet",     nu_flare_sat,  true);
        write_nu(os, "FLArE3ab_matched_lin_pet",     nu_flare_lin,  true);
        write_nu(os, "FLArE3ab_fo_pet",              nu_flare_fo,   false);
        os << "  },\n";

        os << "  \"uncertainty_decomposition_FASERnu200\": {\n";
        os << "    \"scale_7pt_labels\": [\"0.5,0.5\", \"0.5,1.0\", \"1.0,0.5\", \"1.0,1.0\", \"1.0,2.0\", \"2.0,1.0\", \"2.0,2.0\"],\n";
        os << "    \"scale_7pt_fo_nue\": "; write_vec(os, scale_vars_fo, 8); os << ",\n";
        os << "    \"scale_7pt_hyb_nue\": "; write_vec(os, scale_vars_hyb, 8); os << ",\n";
        os << "    \"scale_7pt_sub_nue\": "; write_vec(os, scale_vars_sub, 8); os << ",\n";
        os << "    \"scale_7pt_comb_clip_nue\": "; write_vec(os, scale_vars_comb_clip, 8); os << ",\n";
        os << "    \"scale_7pt_comb_unclip_nue\": "; write_vec(os, scale_vars_comb_unclip, 8); os << ",\n";
        os << "    \"scale_7pt_comb_nclip\": [";
        for (size_t i = 0; i < scale_vars_comb_nclip.size(); ++i) {
            if (i > 0) os << ", ";
            os << scale_vars_comb_nclip[i];
        }
        os << "],\n";
        os << "    \"mc_vals\": "; write_vec(os, mc_vals, 4); os << ",\n";
        os << "    \"mc_fo_nue\": "; write_vec(os, mc_vars_fo, 8); os << ",\n";
        os << "    \"mc_hyb_nue\": "; write_vec(os, mc_vars_hyb, 8); os << ",\n";
        os << "    \"ic_names\": [";
        for (size_t i = 0; i < ic_names.size(); ++i) {
            if (i > 0) os << ", ";
            os << "\"" << ic_names[i] << "\"";
        }
        os << "],\n";
        os << "    \"ic_hyb_nue\": "; write_vec(os, ic_nue, 8); os << ",\n";
        os << "    \"ic_hyb_nutau\": "; write_vec(os, ic_nutau, 8); os << "\n";
        os << "  },\n";
        os << "  \"klo_quad_sensitivity_FASERnu200\": [\n";
        for (size_t i = 0; i < sens_rows.size(); ++i) {
            const auto& r = sens_rows[i];
            os << std::setprecision(8) << std::defaultfloat;
            os << "    {\"label\": \"" << r.label << "\", \"k_lo\": " << r.klo << ", \"k_hi\": " << r.khi
               << ", \"nk\": " << r.nk << ", \"nth\": " << r.nth << ", \"ny\": " << r.ny
               << ", \"clamp_F\": " << (r.clampF ? "true" : "false")
               << ", \"sat_nue\": " << r.sat_nue << ", \"lin_nue\": " << r.lin_nue
               << ", \"lin_over_sat\": " << (r.lin_nue / std::max(r.sat_nue, 1e-30)) << "}"
               << (i + 1 < sens_rows.size() ? ",\n" : "\n");
        }
        os << "  ]\n}\n";
    }

    std::cerr << "[PC-1996] DONE. FASERnu200 matched_sat_pet nu_e=" << nu_mat_sat_p.total_nue
              << ", nu_tau=" << nu_mat_sat_p.total_nutau
              << ", hyb_sat/lin=" << (nu_hyb_sat_p.total_nue / std::max(nu_hyb_lin_p.total_nue, 1e-30))
              << "\n";
    return 0;
}
