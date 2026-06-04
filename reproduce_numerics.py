#!/usr/bin/env python3
# =====================================================================
#  reproduce_numerics.py
#
#  Reproducibility script for
#    "The displacement functional for quantum Markov semigroups:
#     a Cramer-Rao bound, a sharp classification, and relaxation anisotropy"
#    C. Balfagon (ORCID 0009-0003-0835-5519)
#
#  Verifies every numerical claim in the manuscript.  Each check returns
#  PASS/FAIL against the value quoted in the paper (with explicit tolerance).
#
#  Requires: numpy, scipy, sympy.  Run:  python3 reproduce_numerics.py
# =====================================================================
import numpy as np
import scipy.integrate as si
from scipy.linalg import solve_lyapunov, logm, sqrtm, eigh
from scipy.optimize import minimize
import sympy as sp

RNG = np.random.default_rng(0)
RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))

# ---------------------------------------------------------------------
#  Shared linear-algebra helpers
# ---------------------------------------------------------------------
def gellmann(d):
    """Hermitian traceless basis, Tr(B_a B_b)=2 delta_ab."""
    B = []
    for i in range(d):
        for j in range(i + 1, d):
            E = np.zeros((d, d), complex); E[i, j] = 1; E[j, i] = 1; B.append(E)
            E = np.zeros((d, d), complex); E[i, j] = -1j; E[j, i] = 1j; B.append(E)
    for k in range(1, d):
        dg = np.zeros(d)
        for m in range(k): dg[m] = 1
        dg[k] = -k
        B.append(np.diag(dg).astype(complex) * np.sqrt(2.0 / (k * (k + 1))))
    return B

def dissip(rho, Ls):
    rho = np.asarray(rho, dtype=complex); out = np.zeros_like(rho)
    for L in Ls:
        out += L @ rho @ L.conj().T - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)
    return out

def diss_gen(Ls, B):
    nB = len(B); M = np.zeros((nB, nB))
    for a in range(nB):
        for b in range(nB):
            M[a, b] = 0.5 * np.real(np.trace(B[a] @ dissip(B[b], Ls)))
    return M

def comm_gen(H, B):
    nB = len(B); M = np.zeros((nB, nB))
    for a in range(nB):
        for b in range(nB):
            M[a, b] = 0.5 * np.real(np.trace(B[a] @ (-1j * (H @ B[b] - B[b] @ H))))
    return M

def secular_avg(LH, LD):
    """Exact secular projection of LD onto ker(ad_{LH}) (eigenbasis mask)."""
    mu, V = np.linalg.eig(LH); Vi = np.linalg.inv(V); A = Vi @ LD @ V
    mask = np.abs(mu[:, None] - mu[None, :]) < 1e-6
    return np.real(V @ (mask * A) @ Vi)

def lindblad_super(H, Ls, d):
    I = np.eye(d); L = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for Lk in Ls:
        L += (np.kron(Lk.conj(), Lk) - 0.5 * np.kron(I, Lk.conj().T @ Lk)
              - 0.5 * np.kron((Lk.conj().T @ Lk).T, I))
    return L

def fixedpt(L, d):
    ev, VR = np.linalg.eig(L); k = np.argmin(np.abs(ev))
    s = VR[:, k].reshape(d, d, order='F'); s = s / np.trace(s)
    return (s + s.conj().T) / 2

def Srel(rho, logsig):
    w = np.linalg.eigvalsh(rho)
    return float(np.real(sum(x * np.log(x) for x in w if x > 1e-15) - np.trace(rho @ logsig)))

# qubit binary-entropy profile
def phi(r):
    r = min(float(r), 0.999999999999)
    return r * r / 2 if r < 1e-10 else 0.5 * (1 + r) * np.log1p(r) + 0.5 * (1 - r) * np.log1p(-r)

# =====================================================================
print("="*70); print("Prop. 2.5  --  Moments of entropy production"); print("="*70)
# r0 = int EP dt ;  J = int t EP dt ;  <t>_EP = J/r0 >= 1/lambda(0)
def prop_moments():
    d = 2
    sx = np.array([[0, 1], [1, 0]], complex)
    p = 0.65; gtot = 0.2; gd = gtot * p; gu = gtot * (1 - p)
    Ls = [np.sqrt(gd) * np.array([[0, 1], [0, 0]], complex),
          np.sqrt(gu) * np.array([[0, 0], [1, 0]], complex)]
    L = lindblad_super(0.7 * sx, Ls, d); sig = fixedpt(L, d); logsig = logm(sig)
    ev, VR = np.linalg.eig(L); VL = np.linalg.inv(VR)
    b = RNG.standard_normal(3); b *= 0.6 / np.linalg.norm(b)
    P = [sx, np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
    rho0 = 0.5 * (np.eye(2) + sum(b[k] * P[k] for k in range(3)))
    c = VL @ rho0.flatten('F')
    St = lambda t: Srel((VR @ (np.exp(ev * t) * c)).reshape(2, 2, order='F'), logsig)
    def EPt(t):
        rho = (VR @ (np.exp(ev * t) * c)).reshape(2, 2, order='F')
        Lr = (L @ rho.flatten('F')).reshape(2, 2, order='F')
        return -float(np.real(np.trace(Lr @ (logm(rho) - logsig))))
    r0 = St(0.0)
    totEP = si.quad(EPt, 0, 400, limit=600)[0]
    J = si.quad(St, 0, 400, limit=600)[0]
    Jmom = si.quad(lambda t: t * EPt(t), 0, 400, limit=600)[0]
    meant = J / r0; tau0 = r0 / EPt(0.0)
    check("total EP = r0 (integral identity)", abs(totEP - r0) < 1e-4, f"int EP={totEP:.6f}, r0={r0:.6f}")
    check("J = int t*EP dt (Fubini moment identity)", abs(Jmom - J) < 1e-4, f"J={J:.6f}, int t*EP={Jmom:.6f}")
    check("<t>_EP >= 1/lambda(0)", meant >= tau0 - 1e-9, f"<t>_EP={meant:.4f} >= tau0={tau0:.4f}")
prop_moments()

# =====================================================================
print("="*70); print("Prop. (moment hierarchy)  --  M_n >= n!/lambda(0)^n r0 for log-convex decay"); print("="*70)
def prop_hierarchy():
    from math import factorial
    # log-convex S(t)=sum w_j exp(-2 G_j t) (completely monotone); also single-mode equality
    def moments(ws, Gs):
        ws = np.array(ws, float); Gs = np.array(Gs, float)
        S   = lambda t: float(np.sum(ws * np.exp(-2 * Gs * t)))
        EP  = lambda t: float(np.sum(ws * 2 * Gs * np.exp(-2 * Gs * t)))
        r0  = S(0.0); lam0 = EP(0.0) / r0
        T = 200.0 / float(np.min(Gs))
        Ms = [si.quad(lambda t: t**n * EP(t), 0, T, limit=400)[0] for n in range(5)]
        return r0, lam0, Ms
    # multi-mode: strict inequality at every n
    r0, lam0, Ms = moments([0.6, 0.4], [1.0, 3.0])
    ok = all(Ms[n] >= r0 * factorial(n) / lam0**n - 1e-9 for n in range(5))
    check("multi-mode log-convex: M_n >= n!/lambda0^n r0 (n<=4)", ok,
          " ".join(f"n{n}:{Ms[n]:.4f}>={r0*factorial(n)/lam0**n:.4f}" for n in range(5)))
    # single mode: equality at every n
    r0e, lam0e, Mse = moments([1.0], [1.0])
    eq = all(abs(Mse[n] - r0e * factorial(n) / lam0e**n) < 1e-4 for n in range(5))
    check("single mode: M_n = n!/lambda0^n r0 (equality)", eq,
          " ".join(f"n{n}:{Mse[n]:.4f}" for n in range(5)))
prop_hierarchy()

# =====================================================================
print("="*70); print("Prop. 3.2  --  Cubic correction coefficient -1/72"); print("="*70)
def prop_cubic():
    q, m, lam, t = sp.symbols('q m lambda t', positive=True)
    S = q/2*sp.exp(-2*lam*t) - m/6*sp.exp(-3*lam*t)
    r0 = S.subs(t, 0); EP = -sp.diff(S, t).subs(t, 0); J = sp.integrate(S, (t, 0, sp.oo))
    coeff = sp.series(sp.expand(J*EP - r0**2), m, 0, 2).removeO()
    check("J*EP - r0^2 = -q*m/72 + O(m^2)", sp.simplify(coeff + q*m/72) == 0, f"got {coeff}")
prop_cubic()

# =====================================================================
print("="*70); print("Thm 4.5 (classification)  --  necessity witness & per-generator counterexample"); print("="*70)
def classification_checks():
    rng = np.random.default_rng(12345)             # LOCAL rng: do not disturb the global stream
    def Sdiag(p, sig):
        p = np.asarray(p)
        return float(np.sum(p * (np.log(p) - np.log(sig)))) if np.all(p > 1e-14) else np.nan
    # (a) NECESSITY witness: reset generator  d(delta)/dt = -gamma*delta  (every deviation a single mode).
    #     For (d,sigma) != (2,I/2), pick a traceless direction with M3 != 0; a small state must violate.
    sig = np.array([0.5, 0.3, 0.2])
    v = None
    for _ in range(200):
        x = rng.standard_normal(3); x -= x.mean()
        if abs(np.sum(x**3 / sig**2)) > 1e-2: v = x / np.linalg.norm(x); break
    if np.sum(v**3 / sig**2) < 0: v = -v                      # make M3>0 so +eps violates
    eps = 0.15; d0 = eps * v
    EP = float(np.sum(d0 * np.log((sig + d0) / sig)))         # analytic -S'(0); sum(d0)=0
    S = lambda t: Sdiag(sig + np.exp(-t) * d0, sig)
    r0 = S(0.0); J = si.quad(S, 0, 80, limit=300, epsabs=1e-13, epsrel=1e-11)[0]
    ratio_w = J * EP / r0**2
    check("necessity witness (reset gen, sigma=(.5,.3,.2)) violates: J*EP<r0^2",
          ratio_w < 1.0 - 1e-3, f"ratio={ratio_w:.5f} (M3(v)={np.sum(v**3/sig**2):.3f})")
    # (b) PER-GENERATOR counterexample: primitive DB generator at sigma=I/4 with Hadamard-type
    #     eigenmodes (T(v_k,v_k,.)==0 for all k); bound HOLDS for all states though (d,sigma)!=(2,I/2).
    d = 4; sig4 = np.ones(d) / d
    tri = [1.0939, 0.0247, 0.2388, 0.2388, 0.0247, 1.0939]; B = np.zeros((d, d)); idx = 0
    for i in range(d):
        for j in range(i+1, d): B[i, j] = B[j, i] = tri[idx]; idx += 1
    Wm = np.array([[(B[i, j] / sig4[j] if i != j else 0.0) for j in range(d)] for i in range(d)])
    Lg = Wm.copy()
    for j in range(d): Lg[j, j] = -Wm[:, j].sum()
    ev, VR = np.linalg.eig(Lg); Ci = np.linalg.inv(VR)
    dodge = 0.0
    for k in range(d):
        vk = VR[:, k].real
        if abs(vk.sum()) < 1e-6 * np.linalg.norm(vk) and np.linalg.norm(vk) > 1e-9:
            vk = vk / np.linalg.norm(vk); u = vk**2 / sig4**2; u = u - u.mean()
            dodge = max(dodge, np.linalg.norm(u))
    def ratio4(x):
        dd = x - x.mean()
        if np.any(sig4 + dd <= 1e-9): return 5.0
        c = Ci @ dd; Sf = lambda t: Sdiag(sig4 + (VR @ (np.exp(ev * t) * c)).real, sig4)
        r0_ = Sf(0.0)
        if not np.isfinite(r0_) or r0_ < 1e-12: return 5.0
        h = 1e-6; Sig = -(-Sf(2*h) + 8*Sf(h) - 8*Sf(-h) + Sf(-2*h)) / (12*h)
        if Sig <= 0: return 5.0
        return si.quad(Sf, 0, 60, limit=200, epsabs=1e-12, epsrel=1e-10)[0] * Sig / r0_**2
    mn = np.inf
    for _ in range(2000):
        x = rng.standard_normal(4); x -= x.mean(); x *= rng.uniform(0.01, 0.22) / np.max(np.abs(x))
        mn = min(mn, ratio4(x))
    check("per-generator counterexample (I/4 Hadamard-type) dodges: max_k||T(v_k,v_k,.)||=0",
          dodge < 1e-8, f"dodge={dodge:.2e}")
    check("per-generator counterexample: bound HOLDS for all states though (d,sigma)!=(2,I/2)",
          mn >= 1 - 1e-3, f"min ratio over 2000 states={mn:.5f}")
classification_checks()

# =====================================================================
print("="*70); print("Lemma 4.3  --  entropy-profile monotonicity (l'Hopital chain)"); print("="*70)
def lemma_hmono():
    a = np.linspace(1e-6, 40, 400000); w = 2 * a
    num = w * np.cosh(w) - np.sinh(w)                       # > 0  on (0,inf)
    fpgp = np.sinh(w) / (np.sinh(w) + w)                    # f'/g' = sinh2a/(sinh2a+2a)
    t = np.tanh(a); sech2 = 1 - t * t
    alt = t / (t + a * sech2)                               # identity check
    check("w cosh w - sinh w > 0 on (0,inf)", num.min() >= -1e-15, f"min={num.min():.2e}")
    check("f'/g' = sinh2a/(sinh2a+2a) increasing", np.all(np.diff(fpgp) >= -1e-14),
          f"range {fpgp[0]:.4f}->{fpgp[-1]:.4f}")
    check("f'/g' identity with tanh/(tanh+a sech^2)", np.max(np.abs(fpgp - alt)) < 1e-12,
          f"max err={np.max(np.abs(fpgp-alt)):.1e}")
    # h(r)=r arctanh r/phi(r), h(0+)=2
    h0 = (1e-4) * np.arctanh(1e-4) / phi(1e-4)
    check("h(0+) = 2", abs(h0 - 2) < 1e-3, f"h(1e-4)={h0:.5f}")
lemma_hmono()

# =====================================================================
print("="*70); print("Thm 4.4  --  non-perturbative qubit bound  J*EP >= r0^2"); print("="*70)
def thm_qubit_np():
    def arctanh(r): return np.arctanh(min(r, 0.999999999999))
    def bound_check(Gam, c):
        w = c * c; r0 = float(np.linalg.norm(c)); S0 = phi(r0)
        rdot0 = np.sum(-2 * Gam * w) / (2 * r0); EP = -arctanh(r0) * rdot0
        S = lambda t: phi(np.sqrt(np.sum(w * np.exp(-2 * Gam * t))))
        T = 20.0 / Gam.min(); Jmain = si.quad(S, 0, T, limit=400)[0]
        tail = np.sum(w * np.exp(-2 * Gam * T) / (4 * Gam))
        return (Jmain + tail) * EP / S0**2
    # (a) single-mode reference values quoted in the appendix
    vals = {r0: bound_check(np.array([0.5]), np.array([r0])) for r0 in [0.001, 0.3, 0.7, 0.95]}
    ref = {0.001: 1.000, 0.3: 1.008, 0.7: 1.065, 0.95: 1.309}
    ok_vals = all(abs(vals[k] - ref[k]) < 2e-3 for k in ref)
    check("single-mode J*EP/r0^2 values (1.000,1.008,1.065,1.309)", ok_vals,
          ", ".join(f"r0={k}:{vals[k]:.3f}" for k in ref))
    # (b) random symmetric-NSD M, random rho0, including near-pure
    worst = 9.0
    for _ in range(1500):
        k = RNG.integers(2, 4); Gam = RNG.uniform(0.05, 3.0, k); c = RNG.standard_normal(k)
        r0 = RNG.uniform(0.05, 0.97); c *= r0 / np.linalg.norm(c)
        worst = min(worst, bound_check(Gam, c))
    check("J*EP >= r0^2 over 1500 random trajectories", worst >= 1 - 1e-3, f"worst ratio={worst:.5f}")
thm_qubit_np()

# =====================================================================
print("="*70); print("Lemma 5.1  --  strong-coupling averaging  Y_h -> (1/2)A^+ + O(1/h)"); print("="*70)
def lemma_averaging():
    d = 3; B = gellmann(d); nB = len(B)
    Ls = [np.sqrt(0.05) * B[6], np.sqrt(0.20) * B[0], np.sqrt(0.12) * B[2]]   # gapped (case A)
    LD = diss_gen(Ls, B)
    H = sum(RNG.standard_normal(nB)[a] * B[a] for a in range(nB)); H = (H + H.conj().T) / 2
    LH = comm_gen(H, B)
    A = -(secular_avg(LH, LD)); A = (A + A.T) / 2
    mu, U = np.linalg.eigh(A); keep = mu > 1e-7
    Y0 = 0.5 * (U[:, keep] @ np.diag(1 / mu[keep]) @ U[:, keep].T)           # (1/2) A^+
    dcomm = U[:, keep][:, -1]                                                # in commutant
    errs = []
    qcs, qgs = [], []
    dgen = RNG.standard_normal(nB); dgen /= np.linalg.norm(dgen)
    for h in [32, 64, 128, 256]:
        Yh = solve_lyapunov((LD + h * LH).T, -np.eye(nB))
        errs.append((h, np.linalg.norm(Yh - Y0)))
        qcs.append((h, abs(dcomm @ Yh @ dcomm - dcomm @ Y0 @ dcomm)))
        qgs.append((h, abs(dgen @ Yh @ dgen - dgen @ Y0 @ dgen)))
    # O(1/h): h*err approximately constant
    hprod = [h * e for h, e in errs]
    check("||Y_h - (1/2)A^+|| = O(1/h)", max(hprod) / min(hprod) < 1.05,
          "h*||.|| = " + ", ".join(f"{v:.3f}" for v in hprod))
    # O(1/h^2) for commutant quadratic form
    rc = [qcs[i][1] / qcs[i+1][1] for i in range(len(qcs)-1)]
    check("commutant quadratic form O(1/h^2)", min(rc) > 3.3,
          "ratios on doubling h: " + ", ".join(f"{v:.2f}" for v in rc))
    # O(1/h) for generic quadratic form
    rg = [qgs[i][1] / qgs[i+1][1] for i in range(len(qgs)-1)]
    check("generic quadratic form O(1/h)", 1.7 < min(rg) < 2.3,
          "ratios on doubling h: " + ", ".join(f"{v:.2f}" for v in rg))
lemma_averaging()

# =====================================================================
print("="*70); print("Thm 5.2 / Prop 5.3 / Remark  --  anisotropy bounds (sigma=I/d)"); print("="*70)
def aniso_bounds():
    d = 3; B = gellmann(d); nB = len(B)
    def secavg_min(LH, LD):                 # f-functional infimum: <A^+><B>, robust whitening
        Bm = -(LD + LD.T) / 2
        A = -(secular_avg(LH, LD)); A = (A + A.T) / 2
        mu, U = np.linalg.eigh(A); keep = mu > 1e-7
        Apinv = U[:, keep] @ np.diag(1 / mu[keep]) @ U[:, keep].T; Pr = U[:, keep] @ U[:, keep].T
        f = lambda x: ((Pr @ x) @ Apinv @ (Pr @ x)) * ((Pr @ x) @ Bm @ (Pr @ x)) / max((Pr @ x) @ (Pr @ x), 1e-12)**2
        best = 9.0
        for _ in range(12):
            r = minimize(f, RNG.standard_normal(nB), method='BFGS', options={'gtol': 1e-10, 'maxiter': 1500})
            best = min(best, r.fun)
        return best
    def extreme_H_value(LD):
        Bm = -(LD + LD.T) / 2; ev, Vd = np.linalg.eigh(Bm)
        xmin = Vd[:, (ev > 1e-9).argmax()]; xmax = Vd[:, -1]
        vmin = sum(xmin[a] * B[a] for a in range(nB)); vmax = sum(xmax[a] * B[a] for a in range(nB))
        H0 = 1j * (vmin @ vmax - vmax @ vmin); H0 = (H0 + H0.conj().T) / 2
        return secavg_min(comm_gen(H0, B), LD)
    cases = {
        "A":  ([np.sqrt(0.05)*B[6], np.sqrt(0.20)*B[0], np.sqrt(0.12)*B[2]], 0.2232, 0.3650, 0.3650),
        "G1": ([np.sqrt(0.15)*B[0], np.sqrt(0.15)*B[2], np.sqrt(0.15)*B[4], np.sqrt(0.6)*B[7]], 0.1111, 0.1940, 0.2000),
        "G2": ([np.sqrt(0.10)*B[0], np.sqrt(0.10)*B[1], np.sqrt(0.10)*B[2], np.sqrt(0.10)*B[3], np.sqrt(0.5)*B[6]], 0.1538, 0.3069, 0.2667),
        "G3": ([np.sqrt(0.05)*B[6], np.sqrt(0.20)*B[0], np.sqrt(0.12)*B[2], np.sqrt(0.08)*B[4]], 0.2750, 0.4314, 0.4314),
    }
    all_lb = True; g2_above = None; A_eq_ub = None
    for name, (Ls, lb_ref, inf_ref, ub_ref) in cases.items():
        LD = diss_gen(Ls, B); Bm = -(LD + LD.T) / 2; ev = np.linalg.eigvalsh(Bm)
        lmin, lmax = ev[0], ev[-1]; lb = lmin / lmax; ub = 2 * lmin / (lmin + lmax)
        f_ext = extreme_H_value(LD)
        # lower bound must hold; f_ext is an attained value (>= true inf >= lb)
        all_lb = all_lb and (f_ext >= lb - 2e-3)
        if name == "G2": g2_above = f_ext            # extreme-mode != ub here
        if name == "A":  A_eq_ub = abs(f_ext - ub) < 2e-3
        print(f"    case {name}: lb=lmin/lmax={lb:.4f}, extreme-mode f={f_ext:.4f}, ub=2lmin/(lmin+lmax)={ub:.4f}")
    check("lower bound lmin/lmax respected in all gapped cases", all_lb)
    check("case A saturates upper bound (su(2)-rotatable extreme modes)", A_eq_ub)
    check("G2: extreme-mode value != 2lmin/(lmin+lmax) (ub not universal)", abs(g2_above - 0.2667) > 1e-2,
          f"G2 extreme-mode f={g2_above:.4f} vs ub 0.2667")
    # qubit Prop 5.3: 2/3 via exact secular pencil
    Bq = gellmann(2)
    Lsq = [np.sqrt(0.1)*np.array([[0,1],[0,0]],complex), np.sqrt(0.1)*np.array([[0,0],[1,0]],complex)]
    LDq = diss_gen(Lsq, Bq); LHq = comm_gen(np.array([[0,1],[1,0]],complex), Bq)
    Dsym = -(LDq+LDq.T)/2; Dbar = -(secular_avg(LHq,LDq)+secular_avg(LHq,LDq).T)/2
    val = eigh(Dsym, Dbar+1e-9*np.eye(3), eigvals_only=True)
    val = val[val > 1e-6][0]
    check("qubit Prop 5.3: 2/(1+R)=2/3 for R=2", abs(val - 2/3) < 1e-5, f"got {val:.6f}")
    # ground-truth finite-h convergence to upper bound for case A, extreme-mode H
    Ls = cases["A"][0]; LD = diss_gen(Ls, B); Bm = -(LD+LD.T)/2
    ev, Vd = np.linalg.eigh(Bm); xmin=Vd[:,(ev>1e-9).argmax()]; xmax=Vd[:,-1]
    vmin=sum(xmin[a]*B[a] for a in range(nB)); vmax=sum(xmax[a]*B[a] for a in range(nB))
    H0=1j*(vmin@vmax-vmax@vmin); H0=(H0+H0.conj().T)/2
    def inf_finite_h(h):
        M = LD + h*comm_gen(H0,B); Y = solve_lyapunov(M.T, -np.eye(nB))
        f = lambda x: 2*(x@Y@x)*(x@Bm@x)/max(x@x,1e-12)**2
        best=9.0
        for _ in range(20):
            r=minimize(f, RNG.standard_normal(nB), method='BFGS', options={'gtol':1e-10,'maxiter':2000})
            best=min(best,r.fun)
        return best
    seq = {h: inf_finite_h(h) for h in [16, 64, 128]}
    check("ground-truth finite-h ratio -> 0.3650 (case A)", abs(seq[128]-0.3650) < 2e-3,
          "h=16,64,128: " + ", ".join(f"{seq[h]:.4f}" for h in [16,64,128]))
aniso_bounds()

# =====================================================================
print("="*70); print("Theorem (driven qubit)  --  thermal qubit coherent infimum -> 2/(1+R) = 2/3 (R=2)"); print("="*70)
def thermal_qubit_conj():
    sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.array([[1,0],[0,-1]],complex); P=[sx,sy,sz]
    p=0.7; gtot=0.1; gd=gtot*p; gu=gtot*(1-p)
    Ls=[np.sqrt(gd)*np.array([[0,1],[0,0]],complex), np.sqrt(gu)*np.array([[0,0],[1,0]],complex)]
    def lin_inf(h):
        H=h*sx; L=lindblad_super(H,Ls,2); sig=fixedpt(L,2); logsig=logm(sig)
        nsig=np.array([np.real(np.trace(P[k]@sig)) for k in range(3)])
        def drift(n,Hm):
            rho=0.5*(np.eye(2)+sum(n[k]*P[k] for k in range(3)))
            Lr=-1j*(Hm@rho-rho@Hm)+dissip(rho,Ls)
            return np.array([np.real(np.trace(P[k]@Lr)) for k in range(3)])
        M=np.zeros((3,3)); e=1e-6
        for j in range(3):
            ej=np.zeros(3); ej[j]=e; M[:,j]=(drift(nsig+ej,H)-drift(nsig-ej,H))/(2*e)
        def S(n):
            rho=0.5*(np.eye(2)+sum(n[k]*P[k] for k in range(3))); w=np.linalg.eigvalsh(rho)
            if np.any(w<=1e-12): return np.nan
            return np.real(sum(x*np.log(x) for x in w if x>1e-15)-np.trace(rho@logsig))
        G=np.zeros((3,3)); hh=1e-4
        for a in range(3):
            for b in range(3):
                ea=np.zeros(3);ea[a]=hh;eb=np.zeros(3);eb[b]=hh
                G[a,b]=(S(nsig+ea+eb)-S(nsig+ea-eb)-S(nsig-ea+eb)+S(nsig-ea-eb))/(4*hh*hh)
        G=(G+G.T)/2; Y=solve_lyapunov(M.T,-G); Q=-(M.T@G+G@M)
        def r(dd):
            gx=dd@G@dd
            if gx<1e-12: return 9.0
            ep=dd@Q@dd; J=dd@Y@dd
            return J*ep/gx**2 if (ep>0 and J>0) else 9.0
        best=9.0
        for _ in range(25):
            res=minimize(r, RNG.standard_normal(3), method='Nelder-Mead',
                         options={'xatol':1e-9,'fatol':1e-13,'maxiter':4000})
            best=min(best,res.fun)
        return best
    v0=lin_inf(0.0); vinf=lin_inf(10.0)
    check("thermal qubit h=0 linear infimum = 1 (no coherent violation)", abs(v0-1)<1e-3, f"got {v0:.4f}")
    check("thermal qubit strong-h coherent infimum -> 2/3", abs(vinf-2/3)<2e-3, f"got {vinf:.4f}")
thermal_qubit_conj()

# =====================================================================
print("="*70); print("Prop. 6.1  --  MLSI displacement bound  J <= r0/(2 alpha)"); print("="*70)
def prop_mlsi():
    sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.array([[1,0],[0,-1]],complex); P=[sx,sy,sz]
    p=0.65; gtot=0.2; gd=gtot*p; gu=gtot*(1-p)
    Ls=[np.sqrt(gd)*np.array([[0,1],[0,0]],complex), np.sqrt(gu)*np.array([[0,0],[1,0]],complex)]
    L=lindblad_super(0.7*sx,Ls,2); sig=fixedpt(L,2); logsig=logm(sig)
    # alpha_MLSI = inf_rho EP/(2 S)
    alpha=np.inf
    for _ in range(4000):
        bb=RNG.standard_normal(3); bb*=RNG.uniform(0.02,0.95)/np.linalg.norm(bb)
        rr=0.5*(np.eye(2)+sum(bb[k]*P[k] for k in range(3))); w=np.linalg.eigvalsh(rr)
        if np.any(w<1e-9): continue
        S=Srel(rr,logsig)
        if S<1e-6: continue
        Lr=(L@rr.flatten('F')).reshape(2,2,order='F'); EP=-float(np.real(np.trace(Lr@(logm(rr)-logsig))))
        alpha=min(alpha, EP/(2*S))
    # test J <= r0/(2 alpha) for a random state
    ev,VR=np.linalg.eig(L); VL=np.linalg.inv(VR)
    b=RNG.standard_normal(3); b*=0.6/np.linalg.norm(b)
    rho0=0.5*(np.eye(2)+sum(b[k]*P[k] for k in range(3))); c=VL@rho0.flatten('F')
    St=lambda t: Srel((VR@(np.exp(ev*t)*c)).reshape(2,2,order='F'),logsig)
    r0=St(0.0); J=si.quad(St,0,400,limit=600)[0]
    check("MLSI bound  J <= r0/(2 alpha)", J <= r0/(2*alpha)+1e-6,
          f"J={J:.4f} <= r0/(2a)={r0/(2*alpha):.4f}  (alpha={alpha:.4f})")
    # sandwich:  J/r0 <= 1/(2 gap)
    gap=np.min(-np.real(ev[np.abs(np.real(ev))>1e-9]))
    check("displacement constant sandwich J/r0 <= 1/(2 gap)", J/r0 <= 1/(2*gap)+1e-6,
          f"J/r0={J/r0:.4f} <= 1/(2 gap)={1/(2*gap):.4f}")
prop_mlsi()

# =====================================================================
print("\n" + "="*70)
npass = sum(1 for _, ok, _ in RESULTS if ok); ntot = len(RESULTS)
print(f"SUMMARY: {npass}/{ntot} checks passed")
print("="*70)
for name, ok, _ in RESULTS:
    if not ok: print(f"  FAILED: {name}")
import sys; sys.exit(0 if npass == ntot else 1)
