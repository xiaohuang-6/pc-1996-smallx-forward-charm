#!/usr/bin/env python3
"""
verify.py — Deterministic, zero-extra-dependency verification harness for
Physics Commons PC-1996 (PC-001996):
  "Predictive small-x QCD for far-forward charm at momentum fractions near 10^-7"

Refuses python3 -O / PYTHONOPTIMIZE, verifies manifest.json SHA-256 digests, recomputes analytic
SymPy + 80-dps mpmath (or python-flint Arb when available) identities live,
validates all C++17 numerical JSON outputs (with strict NaN/Inf rejection),
checks Rev-1/Rev-2 diagnostics (m2(P_G)+m2(P_q)=17/4608, dilute (c_A A^(1/3))^(gamma-1)
dipole ratio, true r=2.0 rcBK refinement triplet + OFAT sweeps, exact detector
mass/footprint normalizations for all 5 detectors, complete-sum 7-point scale
variation, k_lo/quadrature sensitivity, and split-interval DGLAP moments),
cross-checks neutrino decay integration independently in Python across disk,
centered-rectangle, and off-axis-quadrant footprints, and executes 33 real
tamper-mutation tests (including manifest SHA-256 tampering).

Output is strictly deterministic (no timestamps, hostnames, or temp paths) so
repeated runs and fresh remote clones produce byte-identical stdout.
"""
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

if sys.flags.optimize != 0 or not __debug__:
    sys.stderr.write("ERROR: verify.py refuses optimized execution (python3 -O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 80

try:
    import flint
    flint.ctx.dps = 80
    HAS_FLINT = True
except ImportError:
    HAS_FLINT = False

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO_DIR, "data")


def _reject_nonfinite(val):
    raise ValueError(f"Non-finite JSON constant forbidden: {val}")


def load_json_strict(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_nonfinite)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(root_dir):
    man_path = os.path.join(root_dir, "manifest.json")
    if not os.path.isfile(man_path):
        raise AssertionError("manifest.json missing")
    man = load_json_strict(man_path)
    files = man.get("files")
    if not isinstance(files, dict) or len(files) < 6:
        raise AssertionError("manifest.json files map missing or incomplete")
    checked = 0
    for rel, meta in sorted(files.items()):
        if ".." in rel.split("/") or rel.startswith("/"):
            raise AssertionError(f"unsafe manifest path: {rel}")
        full = os.path.join(root_dir, rel)
        if not os.path.isfile(full):
            raise AssertionError(f"manifest file missing: {rel}")
        expected_sha = meta["sha256"] if isinstance(meta, dict) else meta
        actual_sha = sha256_file(full)
        if actual_sha != expected_sha:
            raise AssertionError(f"SHA-256 mismatch for {rel}: got {actual_sha}, expected {expected_sha}")
        if isinstance(meta, dict) and "bytes" in meta:
            actual_sz = os.path.getsize(full)
            if actual_sz != meta["bytes"]:
                raise AssertionError(f"Byte-size mismatch for {rel}: got {actual_sz}, expected {meta['bytes']}")
        checked += 1
    return checked


def check_analytic_live(analytic):
    """Independently recompute BFKL/MP, Combridge, 2211.10142, 0101199, GBW, and
    primary-source audit invariants and compare to analytic_results.json."""
    # 1. LO BFKL characteristic function & saddle + Airy zero + MP Eq. (38)
    def chi0(g):
        return 2 * mp.digamma(1) - mp.digamma(g) - mp.digamma(1 - g)

    def dchi0(g):
        return -mp.polygamma(1, g) + mp.polygamma(1, 1 - g)

    def d2chi0(g):
        return -mp.polygamma(2, g) - mp.polygamma(2, 1 - g)

    bf = analytic["bfkl_asymptotics"]
    if abs(chi0(mp.mpf("0.5")) - 4 * mp.log(2)) >= mp.mpf("1e-70"):
        raise AssertionError("chi0(1/2) != 4 ln 2")
    if abs(chi0(mp.mpf("0.31")) - chi0(mp.mpf("0.69"))) >= mp.mpf("1e-70"):
        raise AssertionError("chi0 symmetry broken")

    g_s = mp.findroot(lambda g: g * dchi0(g) - chi0(g), mp.mpf("0.6275"))
    g_c = 1 - g_s
    chi_s = chi0(g_s)
    v_c = chi_s / g_s
    chi2_s = d2chi0(g_s)
    xi_1 = mp.findroot(mp.airyai, mp.mpf("-2.3381"))

    if HAS_FLINT:
        def f_arb(gv):
            c0 = 2 * flint.arb(1).digamma() - gv.digamma() - (1 - gv).digamma()
            dc0 = -flint.arb(2).zeta(gv) + flint.arb(2).zeta(1 - gv)
            return gv * dc0 - c0
        gl = flint.arb(mp.nstr(g_s - mp.mpf("1e-40"), 60))
        gh = flint.arb(mp.nstr(g_s + mp.mpf("1e-40"), 60))
        if not (f_arb(gl) < 0 and f_arb(gh) > 0):
            raise AssertionError("Arb saddle bracket failed")
    else:
        if not ((g_s - mp.mpf("1e-40")) * dchi0(g_s - mp.mpf("1e-40")) - chi0(g_s - mp.mpf("1e-40")) < 0
                and (g_s + mp.mpf("1e-40")) * dchi0(g_s + mp.mpf("1e-40")) - chi0(g_s + mp.mpf("1e-40")) > 0):
            raise AssertionError("mpmath saddle bracket failed")

    if abs(mp.mpf(bf["gamma_s"]) - g_s) >= mp.mpf("1e-18"):
        raise AssertionError("gamma_s mismatch")
    if abs(mp.mpf(bf["gamma_c_dipole"]) - g_c) >= mp.mpf("1e-18"):
        raise AssertionError("gamma_c_dipole mismatch")
    if abs(mp.mpf(bf["v_c_lo_bfkl"]) - v_c) >= mp.mpf("1e-18"):
        raise AssertionError("v_c_lo_bfkl mismatch")
    if abs(mp.mpf(bf["chi0_pp_gamma_s"]) - chi2_s) >= mp.mpf("1e-18"):
        raise AssertionError("chi0_pp_gamma_s mismatch")
    if abs(mp.mpf(bf["airy_xi1"]) - xi_1) >= mp.mpf("1e-18"):
        raise AssertionError("airy_xi1 mismatch")

    for nf in (3, 4, 5):
        b = (mp.mpf(11) - mp.mpf(2) / 3 * nf) / 12
        c_lead = mp.sqrt(2 * v_c / b)
        c_sub = (mp.mpf(3) / 4) * xi_1 * (chi2_s / mp.sqrt(2 * b * g_s * chi_s)) ** (mp.mpf(1) / 3)
        rec = bf["traveling_wave_by_nf"][str(nf)]
        if abs(rec["c_lead_lnQs2"] - float(c_lead)) > 1e-12:
            raise AssertionError(f"MP c_lead mismatch for nf={nf}")
        if abs(rec["c_sub_airy_lnQs2"] - float(c_sub)) > 1e-12:
            raise AssertionError(f"MP c_sub mismatch for nf={nf}")

    # 2. Combridge LO + Silvetti-Bonvini 2211.10142 + Ball-Ellis 0101199
    s, m, beta, z1, z2, z, xi1, pt2, m2 = sp.symbols(
        "s m beta z1 z2 z xi1 pt2 m2", positive=True
    )
    c_real = sp.Symbol("c_real", real=True)
    tt = -s / 2 * (1 - beta * c_real)
    ut = -s / 2 * (1 + beta * c_real)
    dsig_gg = (sp.pi / s**2) * (sp.Rational(1, 6) / (tt * ut) - sp.Rational(3, 8) / s**2) * (
        tt**2 + ut**2 + 4 * m**2 * s - 4 * m**4 * s**2 / (tt * ut)
    )
    sig_gg = sp.integrate(sp.simplify((dsig_gg * s * beta / 2).subs(m**2, s * (1 - beta**2) / 4)), (c_real, -1, 1))
    target_gg = (sp.pi / (3 * s)) * (
        (1 + (1 - beta**2) + (1 - beta**2) ** 2 / 16) * sp.log((1 + beta) / (1 - beta))
        - beta / 4 * (7 + 31 * (1 - beta**2) / 4)
    )
    gg_diff = max(
        float(mp.fabs(mp.re(sp.N((sig_gg - target_gg).subs({s: sp.Integer(100), beta: bv}), 80))))
        for bv in [sp.Rational(1, 10), sp.Rational(3, 5), sp.Rational(99, 100)]
    )
    if gg_diff >= 1e-50:
        raise AssertionError(f"Combridge gg mismatch: {gg_diff}")

    dsig_qq = (sp.pi / s**2) * sp.Rational(4, 9) * (tt**2 + ut**2 + 2 * m**2 * s) / s**2
    sig_qq = sp.simplify(sp.integrate((dsig_qq * s * beta / 2).subs(m**2, s * (1 - beta**2) / 4), (c_real, -1, 1)))
    if sp.simplify(sig_qq - sp.Rational(8, 27) * sp.pi / s * beta * (1 + (1 - beta**2) / 2)) != 0:
        raise AssertionError("Combridge qqbar identity failed")

    # 2211.10142 partial on-shell limit -> Combridge
    CA, CF = sp.Integer(3), sp.Rational(4, 3)
    z2_sub = 1 - z1 + 2 * z * sp.sqrt(pt2 * xi1) * c_real
    Mab_on = (1 - 2 * z2 * (1 - z2)) / (z1 * (1 - z1)) - 2 / xi1 * (
        (1 - z1 - z2) / (z1 * (1 - z1))
    ) ** 2 * (pt2 - z1 * z2 / z)
    Mab_avg = sp.simplify(
        sp.expand(sp.limit(Mab_on.subs(z2, z2_sub), xi1, 0)).subs({c_real**2: sp.Rational(1, 2), c_real: 0})
    )
    Mab_exp = (1 + 4 * z * pt2 * (1 - z * pt2 / (z1 * (1 - z1)))) / (z1 * (1 - z1)) - 2
    if sp.simplify(Mab_avg - Mab_exp) != 0:
        raise AssertionError("2211.10142 Mab limit failed")
    f = 1 - z * xi1
    Mnab_on = (
        -1 / (z1 * (1 - z1))
        + 2 / f
        + (1 - 2 * z1) * (z2 - z1) / (z1 * (1 - z1) * f)
        + 2 * z2 / f**2 * (
            2 * (z1 - z * xi1) * z2 / (1 - z1)
            + (1 - f / (1 - z1)) * (1 - (1 - z2) * f / z1)
            + 1 - z2 * f / (1 - z1)
        )
        + 2 / (xi1 * f**2) * (
            -2 * (1 - z2 * f / (1 - z1)) * (1 - (1 - z2) * f / z1) * pt2
            + ((1 - f / (1 - z1)) * (1 - (1 - z2) * f / z1) + 1 - z2 * f / (1 - z1)) * z2 * (z1 + z2 - 1) / z
        )
    )
    Mnab_avg = sp.simplify(
        sp.expand(sp.limit(Mnab_on.subs(z2, z2_sub), xi1, 0)).subs({c_real**2: sp.Rational(1, 2), c_real: 0})
    )
    Mnab_exp = 4 * z1 * (1 - z1) - 2 - 8 * z * pt2 * (1 - z * pt2 / (z1 * (1 - z1)))
    if sp.simplify(Mnab_avg - Mnab_exp) != 0:
        raise AssertionError("2211.10142 Mnab limit failed")
    M2_on = sp.simplify((Mab_exp / (2 * CA) + Mnab_exp / (4 * CF)).subs(z * pt2, z1 * (1 - z1) - m2 / s))
    comb = (sp.Rational(1, 6) / (z1 * (1 - z1)) - sp.Rational(3, 8)) * (
        (1 - z1) ** 2 + z1**2 + 4 * m2 / s - 4 * (m2 / s) ** 2 / (z1 * (1 - z1))
    )
    if sp.simplify(comb / M2_on - 1) != 0:
        raise AssertionError("2211.10142 != Combridge LO")

    # Ball-Ellis hep-ph/0101199 h(g1, g2)
    def mp_beta(a, b):
        return mp.gamma(a) * mp.gamma(b) / mp.gamma(a + b)

    def h_be(g1, g2, N=3):
        return (
            mp.gamma(1 + g1) * mp.gamma(1 - g1) * mp.gamma(1 + g2) * mp.gamma(1 - g2)
            * (
                4 * N * (
                    mp_beta(3 - g1 - g2, 3 - g1 - g2) / (1 - g1 - g2)
                    + mp_beta(3 - g1 - g2, 3 - g1 - g2)
                    / ((1 - g1 - g2) ** 3 * mp_beta(1 - g1, 1 - g2) ** 2)
                )
                - (mp.mpf(2) / N)
                * mp.gamma(2 - g1) * mp.gamma(2 - g2) * mp.gamma(2 - g1 - g2)
                / (mp.gamma(4 - 2 * g1) * mp.gamma(4 - 2 * g2))
                * (7 - 5 * (g1 + g2) + 3 * g1 * g2) / (1 - g1 - g2)
            )
        )

    cc = analytic["combridge_and_cch"]
    h0 = h_be(mp.mpf(0), mp.mpf(0))
    eps = mp.mpf("1e-30")
    hp = (h_be(eps, mp.mpf(0)) - h_be(-eps, mp.mpf(0))) / (2 * eps)
    if abs(h0 - sp.Rational(181, 270)) >= mp.mpf("1e-70") or cc["ball_ellis_h00_exact"] != "181/270":
        raise AssertionError("Ball-Ellis h(0,0) != 181/270")
    if abs(hp - sp.Rational(7291, 4050)) >= mp.mpf("1e-45") or cc["ball_ellis_hp00_exact"] != "7291/4050":
        raise AssertionError("Ball-Ellis h'(0,0) != 7291/4050")
    if abs(float(h_be(g_c, mp.mpf(0)) / h0) - cc["ball_ellis_cch_ratios"][f"{float(g_c):.6f}"]["h_g0_ratio"]) > 1e-10:
        raise AssertionError("Ball-Ellis hybrid ratio mismatch")
    if abs(float(h_be(g_c, g_c) / h0) - cc["ball_ellis_cch_ratios"][f"{float(g_c):.6f}"]["h_gg_ratio"]) > 1e-10:
        raise AssertionError("Ball-Ellis double-off-shell ratio mismatch")
    if float(h_be(g_c, g_c) / h0) <= 10.0 * float(h_be(g_c, mp.mpf(0)) / h0):
        raise AssertionError("Triple-pole ordering check failed")

    # GBW Hankel identity in mpmath
    for kv, qsv in [(0.5, 1.0), (1.2, 1.5)]:
        val = mp.quad(lambda rv: rv * mp.besselj(0, kv * rv) * mp.exp(-rv**2 * qsv**2 / 4), [0, mp.inf])
        ex = 2 / mp.mpf(qsv) ** 2 * mp.exp(-(mp.mpf(kv) ** 2) / mp.mpf(qsv) ** 2)
        if float(abs(val - ex) / ex) >= 1e-14:
            raise AssertionError("mpmath GBW Hankel identity failed")

    # 3. Primary-source audit (dynamic SymPy recomputation, zero hardcoded booleans)
    psa = analytic["primary_source_audit"]
    calc = psa["checked_by_calculation"]
    man = psa["manual_reading_only"]
    if len(calc) != 6 or len(man) != 7:
        raise AssertionError(f"Unexpected audit item counts: {len(calc)}, {len(man)}")
    for item in man:
        if item.get("method") != "manual_reading_only":
            raise AssertionError("manual_reading_only item missing method tag")
        if "verified" in item or "confirmed" in item:
            raise AssertionError("forbidden hardcoded boolean in manual_reading_only")

    x, x1, zz = sp.symbols("x x1 zz", positive=True)
    Ns, CAs, Tf = sp.Integer(3), sp.Integer(3), sp.Rational(1, 2)
    PG_2312 = (
        sp.Rational(3, 8) * CAs**2 / (Ns**2 - 1)
        * (2 * x1 - x)
        * (-136 * x * x1**3 - 64 * x1 * x**3 + 132 * x1**2 * x**2 + 99 * x1**4 + 16 * x**4)
        / (x * x1**5)
    )
    PG_9907 = (
        sp.Rational(9, 64)
        * (2 * x1 - x)
        * (72 * x1**4 - 48 * x1**3 * x + 140 * x1**2 * x**2 - 116 * x1 * x**3 + 29 * x**4)
        / (x * x1**5)
    )
    Pq_2312 = (
        Tf / (Ns * (Ns**2 - 1))
        * (2 * x1 - x) ** 2
        * ((4 * x**2 + 5 * x1**2 - 6 * x1 * x) / x1**5 + Ns**2 / (Ns**2 - 1) * (4 * x**2 + 4 * x1**2 - 6 * x1 * x) / x1**5)
    )
    Pq_9907 = sp.Rational(1, 96) * (2 * x1 - x) ** 2 * (18 * x1**2 - 21 * x1 * x + 14 * x**2) / x1**5
    Pq_0102 = sp.Rational(1, 96) * (2 * x1 - x) ** 2 * (18 * x1**2 - 3 * x1 * x + 14 * x**2) / x1**5

    def mom(P, power):
        fn = sp.simplify(P.subs(x, 2 * zz * x1) * x1)
        return str(sp.simplify(sp.integrate(zz**power * fn, (zz, sp.Rational(1, 2), 1)) - sp.integrate(zz**power * fn, (zz, 0, sp.Rational(1, 2)))))

    if mom(PG_2312, 1) != calc[0]["m1_gain_minus_loss"] or calc[0]["m1_gain_minus_loss"] != "-1899/256":
        raise AssertionError("PG_2312 m1 mismatch")
    if mom(PG_2312, 2) != calc[0]["m2_gain_minus_loss"] or calc[0]["m2_gain_minus_loss"] != "0":
        raise AssertionError("PG_2312 m2 mismatch")
    m2_q23_live = mom(Pq_2312, 2)
    m2_sum_live = str(sp.simplify(sp.sympify(mom(PG_2312, 2)) + sp.sympify(m2_q23_live)))
    if m2_q23_live != calc[0]["m2_singlet_Pq_2312"] or m2_sum_live != calc[0]["m2_sum_PG_plus_Pq_2312"] or m2_sum_live != "17/4608":
        raise AssertionError(f"PG+Pq extra-z m2 sum mismatch: {m2_sum_live}")
    if calc[0].get("total_momentum_conserved_with_extra_z") is not False:
        raise AssertionError("extra-z total momentum flag must be False")
    if mom(PG_9907, 1) != calc[1]["m1_gain_minus_loss"] or calc[1]["m1_gain_minus_loss"] != "-627/256":
        raise AssertionError("PG_9907 m1 mismatch")
    if str(sp.simplify((PG_2312 / PG_9907).subs(x, x1))) != calc[1]["ratio_PG2312_to_PG9907_at_z_half"]:
        raise AssertionError("PG ratio at z=1/2 mismatch")
    if mom(Pq_2312, 1) != calc[2]["m1_2312"] or mom(Pq_9907, 1) != calc[2]["m1_9907"] or mom(Pq_0102, 2) != calc[2]["m2_0102"]:
        raise AssertionError("Pq three-way moment mismatch")
    # Table VII R=0.6 u_v polynomial negativity
    uv099 = 1 + 232.987381 * 0.99 - 238.165353 * 0.99**2
    if not (uv099 < 0 and abs(uv099 - calc[3]["poly_at_x_0p99"]) < 1e-4 and calc[3]["positive_on_0_1"] is False):
        raise AssertionError("Table VII R=0.6 u_v negativity check failed")
    # 1-loop VFNS matching continuity
    if calc[4]["continuity_err_mc"] >= 1e-70 or calc[4]["continuity_err_mb"] >= 1e-70:
        raise AssertionError("VFNS matching continuity check failed")
    # Exact Y=0 dilute per-nucleon dipole ratio (c_A * A^(1/3))^(gamma - 1)
    g_hve = calc[5]["gamma_heavy_e"]
    exp_pb_dil = round((208.0 ** (1.0 / 3.0)) ** (g_hve - 1.0), 6)
    if abs(calc[5]["dilute_y0_ratios"]["NUC_Pb208_c1"] - exp_pb_dil) > 1e-6 or calc[5]["pb208_equals_unity"] is not False:
        raise AssertionError("Dilute Pb208 Y=0 dipole ratio check failed")

    # 4. Kinematics map
    kin = analytic["kinematics_map"]
    if len(kin) != 80:
        raise AssertionError(f"Expected 80 kinematics rows, got {len(kin)}")
    saw_1e7_lhc = False
    saw_1e8_fcc = False
    for r in kin:
        if r["x2_min"] <= 0 or r["y"] >= r["y_max"]:
            raise AssertionError("Unphysical kinematics row")
        if r["x2_sym"] is not None:
            if r["x1_sym"] is None or r["x1_sym"] > 1.0 or r["x2_min"] > r["x2_sym"] * (1 + 1e-6):
                raise AssertionError("Invalid symmetric benchmark row")
        if r["sqrt_s_GeV"] == 13600.0 and r["y"] == 7.82 and r["pT_GeV"] == 0.5 and r["mc_GeV"] == 1.5:
            if 5e-8 < r["x2_min"] < 1e-7:
                saw_1e7_lhc = True
        if r["sqrt_s_GeV"] == 100000.0 and r["y"] >= 8.76 and r["x2_min"] < 1e-8:
            saw_1e8_fcc = True
    if not (saw_1e7_lhc and saw_1e8_fcc):
        raise AssertionError("Missing expected x2~1e-7 LHC or x2<1e-8 FCC kinematic anchor")

    return {
        "gamma_s": bf["gamma_s"],
        "v_c": bf["v_c_lo_bfkl"],
        "h00": cc["ball_ellis_h00_exact"],
        "audit_calc": len(calc),
        "audit_manual": len(man),
        "kin_rows": len(kin),
    }


def _interp_y(run, y_target):
    ys = run["Y_hist"]
    qs = run["Qs2_def1"]
    return float(np.interp(y_target, ys, qs))


def _interp_lam(run, y_target):
    ys = run["Y_hist"]
    ls = run["lam_eff"]
    return float(np.interp(y_target, ys, ls))


def check_rcbk(rcbk):
    err_gbw = rcbk["gbw_hankel_max_rel_err"]
    if not (0.0 <= err_gbw < 1e-3):
        raise AssertionError(f"GBW Hankel rel err too large: {err_gbw}")

    # Convergence: (a) true common factor-of-2 refinement triplet (r = 2.0 on Nr-1, Nth, AND dY!)
    Y7 = 11.51292546
    conv = rcbk["convergence_runs"]
    rc_run = conv["ref2_coarse_60_12_0p10"]
    rm_run = conv["ref2_med_120_24_0p05"]
    rf_run = conv["ref2_fine_240_48_0p025"]
    rk2_run = conv["ref2_rk2_120_24_0p05"]
    # Strictly enforce common refinement ratio r = 2.0 across ALL three axes
    for r_axis, label in [
        ((rm_run["Nr"] - 1) / (rc_run["Nr"] - 1), "Nr_cm"),
        ((rf_run["Nr"] - 1) / (rm_run["Nr"] - 1), "Nr_mf"),
        (rm_run["Nth"] / rc_run["Nth"], "Nth_cm"),
        (rf_run["Nth"] / rm_run["Nth"], "Nth_mf"),
        (rc_run["dY"] / rm_run["dY"], "dY_cm"),
        (rm_run["dY"] / rf_run["dY"], "dY_mf"),
    ]:
        if abs(r_axis - 2.0) > 1e-12:
            raise AssertionError(f"Non-uniform refinement ratio for {label}: {r_axis} != 2.0")

    q_c = _interp_y(rc_run, Y7)
    q_m = _interp_y(rm_run, Y7)
    q_f = _interp_y(rf_run, Y7)

    rk2_arr = rk2_run["Qs2_def1"]
    med_arr = rm_run["Qs2_def1"]
    if len(rk2_arr) != len(med_arr):
        raise AssertionError("RK2 vs RK4 grid length mismatch")
    rk2_rk4_rel = max(abs(a - b) / b for a, b in zip(rk2_arr, med_arr))
    if rk2_rk4_rel >= 1e-3:
        raise AssertionError(f"RK2 vs RK4 disagreement too large: {rk2_rk4_rel}")
    grid_spread = max(abs(q_c - q_f), abs(q_m - q_f)) / q_f
    if grid_spread >= 0.05:
        raise AssertionError(f"rcBK grid spread too large: {grid_spread}")
    # Observed order & GCI (valid because common refinement ratio r = 2.0 is verified above)
    if (q_c - q_m) * (q_m - q_f) > 0 and abs(q_m - q_f) > 1e-12:
        p_obs = math.log(abs(q_c - q_m) / abs(q_m - q_f)) / math.log(2.0)
        p_eff = max(1.0, min(4.0, p_obs))
        gci_fine = 1.25 * abs(q_m - q_f) / (q_f * (2.0**p_eff - 1.0))
        q_rich = q_f + (q_f - q_m) / (2.0**p_eff - 1.0)
    else:
        p_obs = 0.0
        gci_fine = 1.25 * max(abs(q_c - q_f), abs(q_m - q_f)) / q_f
        q_rich = q_f

    # (b) Separate OFAT sweeps (Nr, Nth, dY varied individually around 161, 28, 0.05)
    ofat = rcbk["ofat_convergence_runs"]
    if len(ofat) != 7:
        raise AssertionError(f"Expected 7 OFAT runs, got {len(ofat)}")
    qb = _interp_y(ofat["ofat_base_160_28_0p05"], Y7)
    nr_vals = [_interp_y(ofat[k], Y7) for k in ("ofat_Nr_100_28_0p05", "ofat_base_160_28_0p05", "ofat_Nr_220_28_0p05")]
    nth_vals = [_interp_y(ofat[k], Y7) for k in ("ofat_Nth_160_16_0p05", "ofat_base_160_28_0p05", "ofat_Nth_160_48_0p05")]
    dy_vals = [_interp_y(ofat[k], Y7) for k in ("ofat_dY_160_28_0p10", "ofat_base_160_28_0p05", "ofat_dY_160_28_0p025")]
    ofat_nr_pct = 100.0 * (max(nr_vals) - min(nr_vals)) / qb
    ofat_nth_pct = 100.0 * (max(nth_vals) - min(nth_vals)) / qb
    ofat_dy_pct = 100.0 * (max(dy_vals) - min(dy_vals)) / qb
    if max(ofat_nr_pct, ofat_nth_pct, ofat_dy_pct) >= 5.0:
        raise AssertionError(f"OFAT spread too large: Nr={ofat_nr_pct}%, Nth={ofat_nth_pct}%, dY={ofat_dy_pct}%")

    phys = rcbk["physics_runs"]
    for nm, run in phys.items():
        qs = run["Qs2_def1"]
        if any(v <= 0 for v in qs):
            raise AssertionError(f"Non-positive Qs2 in {nm}")
        for i in range(1, len(qs)):
            if qs[i] < qs[i - 1] * (1.0 - 1e-6):
                raise AssertionError(f"Non-monotone Qs2 in {nm} at index {i}")

    q_mve = _interp_y(phys["AAMQS_MV_e"], Y7)
    q_lin = _interp_y(phys["AAMQS_MV_e_LIN"], Y7)
    q_par = _interp_y(phys["AAMQS_MV_e_PARENT"], Y7)
    q_hve = _interp_y(phys["AAMQS_MV_heavy_e"], Y7)
    q_n14 = _interp_y(phys["NUC_N14_c1"], Y7)
    q_w184 = _interp_y(phys["NUC_W184_c1"], Y7)
    q_w05 = _interp_y(phys["NUC_W184_c05"], Y7)
    q_pb = _interp_y(phys["NUC_Pb208_c1"], Y7)
    lam_fix = _interp_lam(phys["FIXED_AS02"], Y7)

    if not (q_lin > 50.0 * q_mve):
        raise AssertionError("Linear rcBFKL should vastly exceed saturated rcBK Qs2")
    if not (q_par > q_mve):
        raise AssertionError("Parent-dipole kernel should exceed Balitsky kernel Qs2")
    if not (q_pb > q_w184 > q_n14 > q_hve and q_w05 < q_w184):
        raise AssertionError("Nuclear Qs2 ordering violated")
    # Fixed alpha_s = 0.2 asymptotic speed check: lambda_s(Y=11.51) ~ 0.9327 - 3/(2*0.6275*11.51) = 0.725
    if not (0.60 < lam_fix < 0.85):
        raise AssertionError(f"FIXED_AS02 lam_eff out of expected MP bracket: {lam_fix}")

    # Linear F_dip oscillates negative due to N>1 unitarity violation
    f_lin_y7 = rcbk["ugd_profiles"]["AAMQS_MV_e_LIN"]["F_dip"][5]
    if min(f_lin_y7) >= 0.0:
        raise AssertionError("Expected negative oscillation in un-unitarized AAMQS_MV_e_LIN F_dip")
    # Saturated heavy_e xg_dip is positive and monotone in kT/Q
    xg_sat_y7 = rcbk["ugd_profiles"]["AAMQS_MV_heavy_e"]["xg_dip"][5]
    if any(xg_sat_y7[i] < xg_sat_y7[i - 1] - 1e-12 for i in range(1, len(xg_sat_y7))):
        raise AssertionError("xg_dip not monotone for saturated AAMQS_MV_heavy_e")

    # Rev-1: Exact Y=0 dilute per-nucleon dipole ratio check (c_A * A^(1/3))^(gamma - 1)
    dil = rcbk["dilute_per_nucleon_dipole_ratios"]
    g_hve = dil["gamma_heavy_e"]
    for key, A, cA in [("NUC_N14_c1", 14.0, 1.0), ("NUC_W184_c1", 184.0, 1.0), ("NUC_W184_c05", 184.0, 0.5), ("NUC_Pb208_c1", 208.0, 1.0)]:
        exp_rat = (cA * (A ** (1.0 / 3.0))) ** (g_hve - 1.0)
        got_rat = dil[key]["analytic_y0_dilute"]
        if abs(got_rat - exp_rat) > 1e-5:
            raise AssertionError(f"Dilute analytic ratio mismatch for {key}: {got_rat} vs {exp_rat}")
        if abs(dil[key]["y0_ratios"][2] - exp_rat) > 1e-4:
            raise AssertionError(f"Dilute Y=0 r=1e-4 ratio mismatch for {key}")
    dil_pb = dil["NUC_Pb208_c1"]["analytic_y0_dilute"]

    return {
        "gbw_err": round(err_gbw, 8),
        "q_mve_y7": round(q_mve, 4),
        "q_hve_y7": round(q_hve, 4),
        "q_pb_y7": round(q_pb, 4),
        "q_lin_y7": round(q_lin, 2),
        "gci_fine_pct": round(100.0 * gci_fine, 3),
        "p_obs": round(p_obs, 3),
        "q_rich": round(q_rich, 4),
        "rk2_rk4_rel": rk2_rk4_rel,
        "lam_hve_y7": round(_interp_lam(phys["AAMQS_MV_heavy_e"], Y7), 4),
        "lam_fix_y7": round(lam_fix, 4),
        "dilute_pb208_y0": round(dil_pb, 6),
        "ofat_Nr_pct": round(ofat_nr_pct, 4),
        "ofat_Nth_pct": round(ofat_nth_pct, 4),
        "ofat_dY_pct": round(ofat_dy_pct, 4),
    }


def check_dglap(dg):
    runs = dg["runs"]
    if len(runs) != 18:
        raise AssertionError(f"Expected 18 DGLAP/ZR runs, got {len(runs)}")
    for nm, r in runs.items():
        if len(r["momentum_sum"]) != len(dg["Q_save"]):
            raise AssertionError(f"Length mismatch in {nm}")
        for row in r["xg"]:
            if any(v < 0.0 for v in row):
                raise AssertionError(f"Negative xg in {nm}")
    mom_lin = runs["linear_R3p0"]["momentum_sum"][-1]
    mom_zrc = runs["zrcorr_fixedIC_R0.4"]["momentum_sum"][-1]
    mom_lit = runs["zr_literal_eq3_6_R0p4"]["momentum_sum"][-1]
    if abs(mom_lin - 1.0) >= 5e-3:
        raise AssertionError(f"Linear DGLAP momentum violation: {mom_lin}")
    if abs(mom_zrc - 1.0) >= 5e-3:
        raise AssertionError(f"Corrected ZR momentum violation: {mom_zrc}")
    if mom_lit >= 0.95:
        raise AssertionError(f"Literal 2312.12993 Eqs.(3)-(5) should lose >5% momentum, got {mom_lit}")
    # Recombination suppression ordering at x=1e-7 (ix=0), Q=10 GeV (iq=5)
    g_lin = runs["linear_R3p0"]["xg"][5][0]
    g_r04 = runs["zrcorr_fixedIC_R0.4"]["xg"][5][0]
    g_r06 = runs["zrcorr_fixedIC_R0.6"]["xg"][5][0]
    g_r10 = runs["zrcorr_fixedIC_R1.0"]["xg"][5][0]
    g_r30 = runs["zrcorr_fixedIC_R3.0"]["xg"][5][0]
    if not (g_r04 < g_r06 < g_r10 < g_r30 < g_lin):
        raise AssertionError("ZR recombination R-ordering violated at (x=1e-7, Q=10)")
    # Rev-1: Split-interval DGLAP moment decomposition check
    sp_d = dg["dglap_moment_split_R0p4_Q100"]
    for nm, entry in sp_d.items():
        for tag in ("unsplit", "split"):
            rec = entry[tag]
            if abs(rec["mom_tot"] - (rec["mom_S"] + rec["mom_G"])) > 1e-6:
                raise AssertionError(f"mom_tot != mom_S + mom_G in {nm}/{tag}")
    s_lin = sp_d["linear_R3p0"]["split"]["mom_tot"]
    s_pg = sp_d["zr_PG_z2_only_R0p4"]["split"]["mom_tot"]
    s_pq = sp_d["zr_Pq_z2_only_R0p4"]["split"]["mom_tot"]
    s_pmq = sp_d["zr_PG_minus_Pq_z2_R0p4"]["split"]["mom_tot"]
    s_lit = sp_d["zr_literal_z_R0p4"]["split"]["mom_tot"]
    if not (s_pq > s_lin):
        raise AssertionError("Expected positive singlet moment excess from m2(Pq)=+17/4608")
    if abs(s_pmq - s_pg) > 1e-5:
        raise AssertionError("PG_minus_Pq_z2 should match PG_z2_only total momentum")
    if s_lit >= 0.95:
        raise AssertionError("Split-quadrature literal Eqs.(3)-(6) should lose >5% momentum")
    return {
        "mom_lin": round(mom_lin, 6),
        "mom_zrc_0p4": round(mom_zrc, 6),
        "mom_lit_0p4": round(mom_lit, 6),
        "mom_split_pg_0p4": round(s_pg, 6),
        "mom_split_pq_0p4": round(s_pq, 6),
        "mom_split_lit_0p4": round(s_lit, 6),
        "zr_ratio_0p4_to_lin": round(g_r04 / g_lin, 4),
    }


_GL12_X, _GL12_W = np.polynomial.legendre.leggauss(12)
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
M_U_KG = 1.6605390666e-27


def _det_azimuth_frac(det, r):
    if r < 0.0:
        return 0.0
    sh = det["shape"]
    if sh == 0:
        return 1.0 if r <= det["r_max_m"] else 0.0
    if r <= 1e-15:
        return 1.0 if sh == 1 else (0.25 if (det["x0_m"] == 0.0 and det["y0_m"] == 0.0) else 0.0)
    x0, x1, y0, y1 = det["x0_m"], det["x1_m"], det["y0_m"], det["y1_m"]
    if r <= x0 or r <= y0:
        return 0.0
    px_hi = 0.5 * math.pi if x0 <= 0.0 else math.acos(min(1.0, max(0.0, x0 / r)))
    px_lo = 0.0 if r <= x1 else math.acos(min(1.0, max(0.0, x1 / r)))
    py_lo = 0.0 if y0 <= 0.0 else math.asin(min(1.0, max(0.0, y0 / r)))
    py_hi = 0.5 * math.pi if r <= y1 else math.asin(min(1.0, max(0.0, y1 / r)))
    dphi = min(px_hi, py_hi) - max(px_lo, py_lo)
    if dphi <= 0.0:
        return 0.0
    return (2.0 * dphi / math.pi) if sh == 1 else (dphi / (2.0 * math.pi))


def _det_acceptance(det, theta_H, dth):
    if det["shape"] == 0:
        th_max = math.atan2(det["r_max_m"], det["distance_m"])
        if abs(theta_H - dth) >= th_max:
            return 0.0
        if theta_H + dth <= th_max:
            return 1.0
        cmax = (th_max**2 - theta_H**2 - dth**2) / max(2.0 * theta_H * dth, 1e-18)
        phi_hi = 0.0 if cmax >= 1.0 else (math.pi if cmax <= -1.0 else math.acos(cmax))
        return max(0.0, (math.pi - phi_hi) / math.pi)
    L = det["distance_m"]
    rH = L * math.tan(theta_H)
    dr = L * math.tan(min(dth, 1.4))
    r_lo = abs(rH - dr)
    r_hi = rH + dr
    x0, x1, y0, y1 = det["x0_m"], det["x1_m"], det["y0_m"], det["y1_m"]
    r_dmin = 0.0 if det["shape"] == 1 else math.hypot(x0, y0)
    r_dmax = math.hypot(x1, y1)
    if r_lo >= r_dmax or r_hi <= r_dmin:
        return 0.0
    if det["shape"] == 1 and r_hi <= min(x1, y1):
        return 1.0
    if rH < 1e-12 or dr < 1e-12:
        return _det_azimuth_frac(det, rH + dr)
    bps = [0.0, math.pi]
    r2sum = rH * rH + dr * dr
    denom = 2.0 * rH * dr
    for rc in (x0, x1, y0, y1, math.hypot(x0, y0), math.hypot(x1, y0), math.hypot(x0, y1), math.hypot(x1, y1)):
        if r_lo < rc < r_hi:
            ca = (rc * rc - r2sum) / denom
            if -1.0 < ca < 1.0:
                bps.append(math.acos(ca))
    bps.sort()
    acc = 0.0
    for i in range(len(bps) - 1):
        a0, a1 = bps[i], bps[i + 1]
        if a1 - a0 < 1e-14:
            continue
        mid, hlf = 0.5 * (a0 + a1), 0.5 * (a1 - a0)
        for k in range(12):
            al = mid + hlf * _GL12_X[k]
            rv = math.sqrt(max(0.0, r2sum + denom * math.cos(al)))
            acc += _GL12_W[k] * hlf * _det_azimuth_frac(det, rv)
    return acc / math.pi


def _peterson_nodes(eps):
    zs = 0.5 * (_GL64_X + 1.0)
    norm = 0.0
    for k in range(64):
        z = zs[k]
        if 1e-6 < z < 1.0 - 1e-6:
            d = 1.0 - 1.0 / z - eps / (1.0 - z)
            norm += 0.5 * _GL64_W[k] / (z * d * d)
    nodes = []
    for k in range(12):
        z = 0.5 * (_GL12_X[k] + 1.0)
        if 1e-6 < z < 1.0 - 1e-6:
            d = 1.0 - 1.0 / z - eps / (1.0 - z)
            wz = 0.5 * _GL12_W[k] / (norm * z * d * d)
            nodes.append((z, wz))
    return nodes


def recompute_det_nue(ys, ps, grid_mb, det, z_fixed=None, pet_eps=0.035):
    """Independent Python verification of boosted 3-body D->K e nu_e decay yield
    for any detector footprint (disk, centered rectangle, or off-axis quadrant square)."""
    gl_u_x, gl_u_w = np.polynomial.legendre.leggauss(10)
    gl_c_x, gl_c_w = np.polynomial.legendre.leggauss(16)
    br = 0.606 * 0.0649 + 0.244 * 0.1607 + 0.081 * 0.0650 + 0.061 * 0.0395
    mD, mK = 1.87, 0.49368
    Emax = (mD * mD - mK * mK) / (2.0 * mD)
    cc_pref = 0.5 * (0.67e-38 + 0.34e-38) * det["rho_A_cm2"]
    flux_pref = det["lumi_ifb"] * 1e12
    pbeam = 0.5 * det["sqrt_s_GeV"]
    z_nodes = [(z_fixed, 1.0)] if z_fixed is not None else _peterson_nodes(pet_eps)
    tot = 0.0
    for iy in range(len(ys) - 1):
        yc = 0.5 * (ys[iy] + ys[iy + 1])
        dy = ys[iy + 1] - ys[iy]
        for ip in range(len(ps) - 1):
            pTc = 0.5 * (ps[ip] + ps[ip + 1])
            dp = ps[ip + 1] - ps[ip]
            sig = 0.25 * (grid_mb[iy][ip] + grid_mb[iy + 1][ip] + grid_mb[iy][ip + 1] + grid_mb[iy + 1][ip + 1])
            if sig <= 0.0:
                continue
            wc_base = 2.0 * flux_pref * sig * dy * dp
            pLc = math.sqrt(pTc * pTc + 1.5 * 1.5) * math.sinh(yc)
            for z_val, wz in z_nodes:
                pL = min(0.99 * pbeam, z_val * pLc)
                E_H = math.sqrt(pL * pL + pTc * pTc + mD * mD)
                b_H = math.sqrt(pL * pL + pTc * pTc) / E_H
                g_H = E_H / mD
                th_H = math.atan2(pTc, pL)
                for iu in range(10):
                    u = 0.5 * (gl_u_x[iu] + 1.0)
                    wu = 0.5 * gl_u_w[iu] * 12.0 * u * u * (1.0 - u)
                    Es = u * Emax
                    for ic in range(16):
                        ct = gl_c_x[ic]
                        st = math.sqrt(max(0.0, 1.0 - ct * ct))
                        wc = 0.5 * gl_c_w[ic]
                        Enu = g_H * Es * (1.0 + b_H * ct)
                        if Enu < 100.0 or Enu >= 6800.0:
                            continue
                        ppar = g_H * Es * (ct + b_H)
                        pper = Es * st
                        if ppar <= 0.0:
                            continue
                        dth = math.atan2(pper, ppar)
                        f = _det_acceptance(det, th_H, dth)
                        if f <= 0.0:
                            continue
                        tot += wc_base * wz * br * wu * wc * f * cc_pref * Enu
    return tot


def check_charm_and_neutrino(cn):
    ys, ps = cn["y_spec"], cn["pT_spec"]
    ny, np_ = len(ys), len(ps)
    K = cn["K_NLO_FO"]
    g13 = cn["grids_13p6TeV_mb_GeV"]
    for nm, mat in g13.items():
        if len(mat) != ny or any(len(row) != np_ for row in mat):
            raise AssertionError(f"Shape mismatch in 13.6 TeV grid {nm}")
        if any(v < 0.0 for row in mat for v in row):
            raise AssertionError(f"Negative cross section in {nm}")

    # Pointwise NLO K-factor proxy & additive matching identity
    for iy in range(ny):
        for ip in range(np_):
            exp_fo = K * g13["lo_collinear"][iy][ip]
            if abs(g13["fo_nlo_proxy"][iy][ip] - exp_fo) > 1e-7 * max(1.0, exp_fo):
                raise AssertionError("fo_nlo_proxy != K * lo_collinear")
            exp_mat = max(0.0, exp_fo + g13["hyb_rcbk_heavy_e"][iy][ip] - g13["sub_lo_dip_heavy_e"][iy][ip])
            if abs(g13["matched_sat_heavy_e"][iy][ip] - exp_mat) > 1e-7 * max(1.0, exp_mat):
                raise AssertionError("matched_sat_heavy_e additive matching identity violated")

    # Nuclear per-nucleon shadowing R_pA < 1 at forward rapidity y=7.2 (iy=11), low pT=0.5 (ip=3)
    iy_fw = ys.index(7.2)
    ip_lo = min(range(np_), key=lambda i: abs(ps[i] - 0.5))
    s_p = g13["hyb_rcbk_heavy_e"][iy_fw][ip_lo]
    s_n14 = g13["hyb_rcbk_N14"][iy_fw][ip_lo]
    s_w184 = g13["hyb_rcbk_W184"][iy_fw][ip_lo]
    s_pb = g13["hyb_rcbk_Pb208"][iy_fw][ip_lo]
    if not (s_pb < s_w184 < s_n14 < s_p):
        raise AssertionError(f"Nuclear shadowing ordering violated at y=7.2,pT={ps[ip_lo]}: Pb={s_pb}, W={s_w184}, N14={s_n14}, p={s_p}")

    # Neutrino yields & bin sums
    nuy = cn["neutrino_yields"]
    if len(nuy) != 21:
        raise AssertionError(f"Expected 21 neutrino yield entries, got {len(nuy)}")
    for nm, rec in nuy.items():
        se = sum(rec["nue_bins"])
        st = sum(rec["nutau_bins"])
        if abs(se - rec["total_nue"]) > 1e-5 * max(1.0, se):
            raise AssertionError(f"nu_e bin sum mismatch in {nm}")
        if abs(st - rec["total_nutau"]) > 1e-5 * max(1.0, st):
            raise AssertionError(f"nu_tau bin sum mismatch in {nm}")

    y_pet = nuy["FASERnu200_hyb_sat_peterson"]["total_nue"]
    y_z90 = nuy["FASERnu200_hyb_sat_z090"]["total_nue"]
    y_del = nuy["FASERnu200_hyb_sat_delta"]["total_nue"]
    y_rem = nuy["FASERnu200_hyb_sat_remnant"]["total_nue"]
    y_lin = nuy["FASERnu200_hyb_lin_peterson"]["total_nue"]
    if not (y_pet < y_z90 < y_del < y_rem):
        raise AssertionError("Fragmentation hardness ordering violated")
    if not (y_pet < y_lin):
        raise AssertionError("Saturation suppression violated in FASERnu yield")

    # Rev-2: Exact detector target mass & transverse footprint consistency checks
    ds = cn["detector_specs"]
    expected_masses = {
        "FASERnu_200ifb": 1100.0,
        "FASERnu_9p5ifb_324kg": 324.1,
        "SNDLHC_250ifb": 830.0,
        "FLArE_FPF_3iab_14TeV": 9772.0,
    }
    if len(ds) != 5:
        raise AssertionError(f"Expected 5 detector_specs, got {len(ds)}")
    for dname, dspec in ds.items():
        if abs(dspec["area_integral_cm2"] - dspec["area_cm2"]) / dspec["area_cm2"] > 1e-4:
            raise AssertionError(f"Area integral mismatch for {dname}")
        if abs(dspec["effective_mass_kg"] - dspec["mass_kg"]) / dspec["mass_kg"] > 1e-4:
            raise AssertionError(f"Effective mass mismatch for {dname}")
        rho_exp = dspec["mass_kg"] / (dspec["area_cm2"] * M_U_KG)
        if abs(dspec["rho_A_cm2"] - rho_exp) / rho_exp > 1e-4:
            raise AssertionError(f"rho_A mismatch for {dname}")
        if dname in expected_masses and abs(dspec["mass_kg"] - expected_masses[dname]) > 0.1:
            raise AssertionError(f"Unexpected published mass for {dname}: {dspec['mass_kg']}")
    if abs(ds["FASER_elec_176p8ifb"]["rho_A_cm2"] - ds["FASERnu_200ifb"]["rho_A_cm2"]) / ds["FASERnu_200ifb"]["rho_A_cm2"] > 1e-4:
        raise AssertionError("FASER_elec_176p8ifb should share FASERnu_200ifb W column density")

    # Independent Python cross-check of C++ neutrino integrator across ALL 3 footprint shapes!
    py_del = recompute_det_nue(ys, ps, g13["hyb_rcbk_heavy_e"], ds["FASERnu_200ifb"], z_fixed=1.00)
    py_z90 = recompute_det_nue(ys, ps, g13["hyb_rcbk_heavy_e"], ds["FASERnu_200ifb"], z_fixed=0.90)
    py_rem = recompute_det_nue(ys, ps, g13["hyb_rcbk_heavy_e"], ds["FASERnu_200ifb"], z_fixed=1.08)
    py_9p5 = recompute_det_nue(ys, ps, g13["matched_sat_heavy_e"], ds["FASERnu_9p5ifb_324kg"], z_fixed=None, pet_eps=0.035)
    py_e177 = recompute_det_nue(ys, ps, g13["matched_sat_heavy_e"], ds["FASER_elec_176p8ifb"], z_fixed=None, pet_eps=0.035)
    py_snd = recompute_det_nue(ys, ps, g13["matched_sat_heavy_e"], ds["SNDLHC_250ifb"], z_fixed=None, pet_eps=0.035)
    for label, py_v, cpp_v in [
        ("delta(z=1.0)", py_del, y_del), ("z090", py_z90, y_z90), ("remnant(z=1.08)", py_rem, y_rem),
        ("FASERnu9p5_disk", py_9p5, nuy["FASERnu9p5_matched_sat_pet"]["total_nue"]),
        ("FASERelec177_disk", py_e177, nuy["FASERelec177_matched_sat_pet"]["total_nue"]),
        ("SNDLHC250_quadrant", py_snd, nuy["SNDLHC250_matched_sat_pet"]["total_nue"]),
    ]:
        if abs(py_v - cpp_v) / max(cpp_v, 1e-12) > 1e-5:
            raise AssertionError(f"Cross-language neutrino check failed for {label}: py={py_v:.6f} vs cpp={cpp_v:.6f}")

    # Uncertainty decomposition consistency
    ud = cn["uncertainty_decomposition_FASERnu200"]
    if len(ud["scale_7pt_fo_nue"]) != 7 or len(ud["scale_7pt_hyb_nue"]) != 7:
        raise AssertionError("7-point scale array length != 7")
    if abs(ud["scale_7pt_hyb_nue"][3] - y_pet) / y_pet > 1e-5:
        raise AssertionError("Central (1.0,1.0) hybrid scale point != baseline yield")
    mc_h = ud["mc_hyb_nue"]
    if not (mc_h[0] > mc_h[1] > mc_h[2] > mc_h[3]):
        raise AssertionError("m_c hierarchy violated in hybrid yield")
    # Also verify nuclear shadowing on integrated FASERnu200 hybrid yield!
    ic_map = dict(zip(ud["ic_names"], ud["ic_hyb_nue"]))
    if not (ic_map["NUC_Pb208_c1"] < ic_map["NUC_W184_c1"] < ic_map["NUC_N14_c1"] < ic_map["AAMQS_MV_heavy_e"]):
        raise AssertionError("Nuclear shadowing ordering violated in FASERnu200 hybrid yield")

    # Rev-1: Complete-sum 7-point scale variation consistency & clip counts
    cc = cn["clip_counts"]
    if cc["13p6TeV_sat"] != 0 or cc["13p6TeV_lin"] <= 0:
        raise AssertionError(f"Unexpected 13.6 TeV clip counts: {cc}")
    if len(ud["scale_7pt_sub_nue"]) != 7 or len(ud["scale_7pt_comb_clip_nue"]) != 7 or len(ud["scale_7pt_comb_unclip_nue"]) != 7:
        raise AssertionError("Complete-sum 7-point scale array length != 7")
    for i in range(7):
        exp_u = ud["scale_7pt_fo_nue"][i] + ud["scale_7pt_hyb_nue"][i] - ud["scale_7pt_sub_nue"][i]
        if abs(ud["scale_7pt_comb_unclip_nue"][i] - exp_u) > 1e-4:
            raise AssertionError(f"Complete-sum unclipped mismatch at scale index {i}")
        if ud["scale_7pt_comb_nclip"][i] == 0 and abs(ud["scale_7pt_comb_clip_nue"][i] - exp_u) > 1e-4:
            raise AssertionError(f"Complete-sum clipped != unclipped despite nclip=0 at index {i}")

    # Rev-1: k_lo / quadrature sensitivity diagnostic (sat stable, lin unstable)
    sens = {r["label"]: r for r in cn["klo_quad_sensitivity_FASERnu200"]}
    r_s15 = sens["ref_0.15_25_96x20x32_clamp"]
    r_s08 = sens["ref_0.08_25_96x20x32_clamp"]
    if abs(r_s08["sat_nue"] - r_s15["sat_nue"]) / r_s15["sat_nue"] >= 0.02:
        raise AssertionError("Saturated yield unexpectedly unstable across k_lo 0.15 -> 0.08")
    if abs(r_s08["lin_nue"] - r_s15["lin_nue"]) / r_s15["lin_nue"] <= 0.20:
        raise AssertionError("Expected strong IR instability in linear yield across k_lo 0.15 -> 0.08")
    r_nc15 = sens["ref_0.15_25_48x18x32_noclamp"]
    if r_nc15["lin_nue"] >= 0.5 * r_s15["lin_nue"]:
        raise AssertionError("Expected large clamp vs no-clamp shift in linear yield at k_lo=0.15")

    return {
        "fasernu200_mat_sat_nue": round(nuy["FASERnu200_matched_sat_pet"]["total_nue"], 4),
        "fasernu200_mat_sat_nutau": round(nuy["FASERnu200_matched_sat_pet"]["total_nutau"], 4),
        "fasernu200_comb_7pt_min": round(min(ud["scale_7pt_comb_clip_nue"]), 2),
        "fasernu200_comb_7pt_max": round(max(ud["scale_7pt_comb_clip_nue"]), 2),
        "fasernu200_hyb_sat_pet": round(y_pet, 4),
        "fasernu200_hyb_lin_pet": round(y_lin, 4),
        "fasernu200_lin_96_k0p15": round(r_s15["lin_nue"], 2),
        "fasernu200_lin_96_k0p08": round(r_s08["lin_nue"], 2),
        "fasernu200_hyb_z090": round(y_z90, 4),
        "fasernu200_hyb_delta": round(y_del, 4),
        "fasernu200_hyb_remnant": round(y_rem, 4),
        "rpa_W184_y7p2_pt0p5": round(s_w184 / s_p, 4),
        "rpa_Pb208_y7p2_pt0p5": round(s_pb / s_p, 4),
        "flare3ab_mat_sat_nue": round(nuy["FLArE3ab_matched_sat_pet"]["total_nue"], 2),
        "flare3ab_mat_sat_nutau": round(nuy["FLArE3ab_matched_sat_pet"]["total_nutau"], 2),
        "fasernu9p5_mat_sat_nue": round(nuy["FASERnu9p5_matched_sat_pet"]["total_nue"], 4),
        "faserelec177_mat_sat_nue": round(nuy["FASERelec177_matched_sat_pet"]["total_nue"], 4),
        "sndlhc250_mat_sat_nue": round(nuy["SNDLHC250_matched_sat_pet"]["total_nue"], 4),
        "clip_lin_13p6": cc["13p6TeV_lin"],
    }


def run_tamper_tests(analytic, rcbk, dglap, cn):
    """Execute 33 real tamper mutation tests and confirm ALL 33 are rejected."""
    tests = []

    def must_fail(name, fn):
        try:
            fn()
        except AssertionError:
            tests.append((name, True))
            return
        tests.append((name, False))

    # 1-7: Analytic / audit mutations
    def m1():
        a = copy.deepcopy(analytic); a["bfkl_asymptotics"]["gamma_s"] = "0.627550"; check_analytic_live(a)
    def m2():
        a = copy.deepcopy(analytic); a["bfkl_asymptotics"]["v_c_lo_bfkl"] = "4.883400"; check_analytic_live(a)
    def m3():
        a = copy.deepcopy(analytic); a["bfkl_asymptotics"]["traveling_wave_by_nf"]["3"]["c_sub_airy_lnQs2"] *= 4.0; check_analytic_live(a)
    def m4():
        a = copy.deepcopy(analytic); a["combridge_and_cch"]["ball_ellis_h00_exact"] = "181/271"; check_analytic_live(a)
    def m5():
        a = copy.deepcopy(analytic); a["primary_source_audit"]["checked_by_calculation"][0]["m1_gain_minus_loss"] = "0"; check_analytic_live(a)
    def m6():
        a = copy.deepcopy(analytic); a["primary_source_audit"]["manual_reading_only"][0]["verified"] = True; check_analytic_live(a)
    def m7():
        a = copy.deepcopy(analytic); a["kinematics_map"][0]["x2_min"] = -1.0; check_analytic_live(a)

    # 8-13: rcBK mutations
    def m8():
        r = copy.deepcopy(rcbk); r["gbw_hankel_max_rel_err"] = 0.05; check_rcbk(r)
    def m9():
        r = copy.deepcopy(rcbk); r["convergence_runs"]["ref2_rk2_120_24_0p05"]["Qs2_def1"][-1] *= 1.02; check_rcbk(r)
    def m10():
        r = copy.deepcopy(rcbk); r["physics_runs"]["AAMQS_MV_e"]["Qs2_def1"][30] = -0.1; check_rcbk(r)
    def m11():
        r = copy.deepcopy(rcbk); r["physics_runs"]["AAMQS_MV_e"]["Qs2_def1"][50] = r["physics_runs"]["AAMQS_MV_e"]["Qs2_def1"][49] * 0.9; check_rcbk(r)
    def m12():
        r = copy.deepcopy(rcbk); r["physics_runs"]["NUC_Pb208_c1"]["Qs2_def1"] = list(r["physics_runs"]["AAMQS_MV_heavy_e"]["Qs2_def1"]); check_rcbk(r)
    def m13():
        r = copy.deepcopy(rcbk); r["physics_runs"]["FIXED_AS02"]["lam_eff"] = [0.25] * len(r["physics_runs"]["FIXED_AS02"]["lam_eff"]); check_rcbk(r)

    # 14-17: DGLAP/ZR mutations
    def m14():
        d = copy.deepcopy(dglap); d["runs"]["linear_R3p0"]["momentum_sum"][-1] = 0.90; check_dglap(d)
    def m15():
        d = copy.deepcopy(dglap); d["runs"]["zrcorr_fixedIC_R0.4"]["momentum_sum"][-1] = 0.91; check_dglap(d)
    def m16():
        d = copy.deepcopy(dglap); d["runs"]["zr_literal_eq3_6_R0p4"]["momentum_sum"][-1] = 1.00; check_dglap(d)
    def m17():
        d = copy.deepcopy(dglap); d["runs"]["zrcorr_fixedIC_R0.4"]["xg"][5][0] = d["runs"]["linear_R3p0"]["xg"][5][0] * 1.1; check_dglap(d)

    # 18-23: Charm, nuclear shadowing, matching & neutrino mutations
    def m18():
        c = copy.deepcopy(cn); c["grids_13p6TeV_mb_GeV"]["fo_nlo_proxy"][0][0] *= 1.05; check_charm_and_neutrino(c)
    def m19():
        c = copy.deepcopy(cn); c["grids_13p6TeV_mb_GeV"]["matched_sat_heavy_e"][5][5] *= 1.20; check_charm_and_neutrino(c)
    def m20():
        c = copy.deepcopy(cn); c["grids_13p6TeV_mb_GeV"]["hyb_rcbk_Pb208"][11][3] = c["grids_13p6TeV_mb_GeV"]["hyb_rcbk_heavy_e"][11][3] * 1.5; check_charm_and_neutrino(c)
    def m21():
        c = copy.deepcopy(cn); c["neutrino_yields"]["FASERnu200_hyb_sat_remnant"]["total_nue"] *= 12.0; c["neutrino_yields"]["FASERnu200_hyb_sat_remnant"]["nue_bins"] = [12.0 * v for v in c["neutrino_yields"]["FASERnu200_hyb_sat_remnant"]["nue_bins"]]; check_charm_and_neutrino(c)
    def m22():
        c = copy.deepcopy(cn); c["neutrino_yields"]["FASERnu200_matched_sat_pet"]["total_nue"] += 1.0; check_charm_and_neutrino(c)
    def m23():
        c = copy.deepcopy(cn); c["uncertainty_decomposition_FASERnu200"]["mc_hyb_nue"][3] = c["uncertainty_decomposition_FASERnu200"]["mc_hyb_nue"][0] * 2.0; check_charm_and_neutrino(c)

    # 24: Manifest SHA-256 tamper in isolated tempdir (copy all listed files, flip 1 byte)
    def m24():
        tmp = tempfile.mkdtemp(prefix="pc1996_tamper_")
        try:
            man = load_json_strict(os.path.join(REPO_DIR, "manifest.json"))
            shutil.copy2(os.path.join(REPO_DIR, "manifest.json"), os.path.join(tmp, "manifest.json"))
            target_rel = None
            for rel in sorted(man["files"].keys()):
                src = os.path.join(REPO_DIR, rel)
                dst = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                if target_rel is None and rel.endswith(".md"):
                    target_rel = dst
            with open(target_rel, "a", encoding="utf-8") as f:
                f.write(" ")
            try:
                verify_manifest(tmp)
            except AssertionError as exc:
                if "SHA-256 mismatch" not in str(exc):
                    raise RuntimeError(f"wrong failure mode: {exc}")
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # 25-29: Rev-1 invariant mutations
    def m25():
        a = copy.deepcopy(analytic); a["primary_source_audit"]["checked_by_calculation"][0]["m2_sum_PG_plus_Pq_2312"] = "0"; check_analytic_live(a)
    def m26():
        r = copy.deepcopy(rcbk); r["dilute_per_nucleon_dipole_ratios"]["NUC_Pb208_c1"]["analytic_y0_dilute"] = 1.0; check_rcbk(r)
    def m27():
        c = copy.deepcopy(cn); c["uncertainty_decomposition_FASERnu200"]["scale_7pt_comb_clip_nue"][4] *= 1.10; check_charm_and_neutrino(c)
    def m28():
        c = copy.deepcopy(cn)
        for row in c["klo_quad_sensitivity_FASERnu200"]:
            if row["label"] == "ref_0.08_25_96x20x32_clamp":
                row["lin_nue"] = 240.0
        check_charm_and_neutrino(c)
    def m29():
        d = copy.deepcopy(dglap); d["dglap_moment_split_R0p4_Q100"]["zr_Pq_z2_only_R0p4"]["split"]["mom_tot"] = 0.990; check_dglap(d)

    # 30-33: Rev-2 invariant mutations (uniform r=2 refinement & detector mass/footprint)
    def m30():
        r = copy.deepcopy(rcbk); r["convergence_runs"]["ref2_coarse_60_12_0p10"]["Nr"] = 100; check_rcbk(r)
    def m31():
        c = copy.deepcopy(cn); c["detector_specs"]["SNDLHC_250ifb"]["mass_kg"] = 17800.0; check_charm_and_neutrino(c)
    def m32():
        c = copy.deepcopy(cn); c["detector_specs"]["FASERnu_200ifb"]["area_integral_cm2"] *= 1.25; check_charm_and_neutrino(c)
    def m33():
        c = copy.deepcopy(cn); c["neutrino_yields"]["SNDLHC250_matched_sat_pet"]["total_nue"] *= 20.0; c["neutrino_yields"]["SNDLHC250_matched_sat_pet"]["nue_bins"] = [20.0 * v for v in c["neutrino_yields"]["SNDLHC250_matched_sat_pet"]["nue_bins"]]; check_charm_and_neutrino(c)

    for nm, fn in [
        ("T01_gamma_s", m1), ("T02_v_c", m2), ("T03_MP_c_sub_factor4", m3),
        ("T04_ball_ellis_h00", m4), ("T05_PG2312_m1_zeroed", m5), ("T06_manual_hardcoded_bool", m6),
        ("T07_negative_x2_min", m7), ("T08_gbw_hankel_err", m8), ("T09_rk2_rk4_drift", m9),
        ("T10_negative_Qs2", m10), ("T11_nonmonotone_Qs2", m11), ("T12_nuclear_Qs2_order", m12),
        ("T13_fixed_as02_speed", m13), ("T14_linear_dglap_mom", m14), ("T15_zrcorr_mom", m15),
        ("T16_zr_literal_mom", m16), ("T17_zr_suppression", m17), ("T18_k_nlo_proxy", m18),
        ("T19_additive_matching", m19), ("T20_nuclear_rpa_shadowing", m20), ("T21_remnant_12x_bug", m21),
        ("T22_neutrino_bin_sum", m22), ("T23_mc_hierarchy", m23), ("T24_manifest_sha256", m24),
        ("T25_m2_singlet_17_4608", m25), ("T26_dilute_pb208_ratio", m26),
        ("T27_complete_sum_7pt_scale", m27), ("T28_klo_lin_instability", m28),
        ("T29_dglap_split_sum", m29), ("T30_ref2_mixed_ratio", m30),
        ("T31_det_mass_mismatch", m31), ("T32_det_area_integral", m32),
        ("T33_snd_footprint_overcount", m33),
    ]:
        must_fail(nm, fn)

    rejected = sum(1 for _, ok in tests if ok)
    failed = [nm for nm, ok in tests if not ok]
    if rejected != len(tests):
        raise AssertionError(f"Tamper tests NOT rejected: {failed}")
    return rejected, len(tests)


def main():
    run_tamper = ("--no-tamper" not in sys.argv)
    n_manifest = verify_manifest(REPO_DIR)
    analytic = load_json_strict(os.path.join(DATA_DIR, "analytic_results.json"))
    rcbk = load_json_strict(os.path.join(DATA_DIR, "rcbk_evolution.json"))
    dglap = load_json_strict(os.path.join(DATA_DIR, "dglap_zr_evolution.json"))
    cn = load_json_strict(os.path.join(DATA_DIR, "charm_and_neutrino.json"))

    s_an = check_analytic_live(analytic)
    s_bk = check_rcbk(rcbk)
    s_dg = check_dglap(dglap)
    s_cn = check_charm_and_neutrino(cn)

    if run_tamper:
        rej, tot = run_tamper_tests(analytic, rcbk, dglap, cn)
    else:
        rej, tot = 0, 0

    backend = "python-flint-arb" if HAS_FLINT else "mpmath-80dps"
    summary = {
        "problem": "PC-1996",
        "claim": "partial result",
        "manifest_files_verified": n_manifest,
        "analytic_backend": backend,
        "analytic": s_an,
        "rcbk": s_bk,
        "dglap_zr": s_dg,
        "charm_neutrino": s_cn,
        "tamper_rejected": f"{rej}/{tot}",
    }
    print(f"MANIFEST_OK={n_manifest}")
    print(f"ANALYTIC_OK=True BACKEND={backend}")
    print(f"RCBK_OK=True GBW_ERR={s_bk['gbw_err']} GCI_FINE_PCT={s_bk['gci_fine_pct']}")
    print(f"DGLAP_ZR_OK=True MOM_LIN={s_dg['mom_lin']} MOM_ZRC={s_dg['mom_zrc_0p4']} MOM_LIT={s_dg['mom_lit_0p4']}")
    print(f"CHARM_NU_OK=True FASERNU200_ADD_COMB_SAT_NUE={s_cn['fasernu200_mat_sat_nue']} NUTAU={s_cn['fasernu200_mat_sat_nutau']} COMB_7PT=[{s_cn['fasernu200_comb_7pt_min']},{s_cn['fasernu200_comb_7pt_max']}]")
    print(f"TAMPER_TESTS_REJECTED={rej}/{tot}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
