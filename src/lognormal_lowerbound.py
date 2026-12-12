"""
Log-normal spectral measure  d mu = (2 pi s2)^(-1/2) exp(-(ln x)^2/(2 s2)) dx/x   (x>0),  moments m_k = exp(s2 k^2/2).
Classical indeterminate moment problem (Stieltjes 1894).

f(x) = sin(w ln x), w = pi/s2, satisfies <f, x^k> = 0 for all integers k>=0  =>  f is orthogonal to every polynomial, so

    L(t) = 1 - sum_n |phi_n(t)|^2  >=  |<f, e^{-iEt}>|^2 / ||f||^2 ,   ||f||^2 = (1 - exp(-2 pi^2/s2))/2 .

Parts:
  1. verify <f,x^k> = 0 (analytic formula and direct quadrature, 300 digits)
  2. scan of the rigorous lower bound over (s2, t)
  3. cross-check for s2 = 0.3: direct Bessel sums S_N (N=14)  =>  chain  L_lower <= L <= 1 - S_N  and  L <= Taylor bound

Usage:  python src/lognormal_lowerbound.py            (part 3 takes a few minutes)
        python src/lognormal_lowerbound.py --fast     (skip part 3)
"""
import sys
import numpy as np
import mpmath as mp
from scipy.special import gammaln


# ---------------------------------------------------------------- Lanczos data from moments (high precision)
def lanczos_from_moments(s2, N, dps=300):
    mp.mp.dps = dps
    s2 = mp.mpf(s2)
    mom = [mp.e ** (s2 * k * k / 2) for k in range(2 * N + 3)]
    ip = lambda p, r: sum(p[i] * r[j] * mom[i + j] for i in range(len(p)) for j in range(len(r)))
    xm = lambda p: [mp.mpf(0)] + p
    pp, p = [mp.mpf(0)], [mp.mpf(1)]
    al, be = [], [mp.mpf(0)]
    nrm, npv = ip(p, p), None
    for n in range(N):
        a = ip(xm(p), p) / nrm
        al.append(a)
        new = xm(p)
        new = [new[i] - a * (p[i] if i < len(p) else 0) for i in range(len(new))]
        if n > 0:
            bb = nrm / npv
            be.append(bb)
            new = [new[i] - bb * (pp[i] if i < len(pp) else 0) for i in range(len(new))]
        pp, p = p, new
        npv, nrm = nrm, ip(new, new)
    be.append(nrm / npv)
    return np.array([float(a) for a in al]), np.array([float(b) for b in be])   # alpha_0.., beta_0(=0), beta_1..


# ---------------------------------------------------------------- <f, e_t> by uniform quadrature in u = ln x
def lower_bound(s2, ts, du=1e-5, lo=-10, hi=12):
    w = np.pi / s2
    g = np.zeros(len(ts), complex)
    for a0 in np.arange(lo, hi, 1.0):
        u = np.arange(a0, a0 + 1.0, du)
        wt = np.sin(w * u) * np.exp(-u * u / (2 * s2)) / np.sqrt(2 * np.pi * s2) * du
        x = np.exp(u)
        for i, t in enumerate(ts):
            g[i] += np.sum(wt * np.exp(-1j * t * x))
    nf = 0.5 * (1 - np.exp(-2 * np.pi ** 2 / s2))
    return np.abs(g) ** 2 / nf


def chunks(lo, hi, du, size=2_000_000):
    n = int(round((hi - lo) / du))
    for s in range(0, n, size):
        yield lo + du * np.arange(s, min(n, s + size))


def part1():
    mp.mp.dps = 300
    s2 = mp.mpf("0.3")
    w = mp.pi / s2
    print("== 1. orthogonality of f = sin(pi ln x / s2) to x^k, s2=0.3 (300 digits) ==")
    print(" analytic :", [mp.nstr(mp.e ** (s2 * (k * k - w * w) / 2) * mp.sin(s2 * k * w), 3) for k in range(5)])
    phi = lambda u: mp.e ** (-u * u / (2 * s2)) / mp.sqrt(2 * mp.pi * s2)
    for k in range(4):
        v = mp.quad(lambda u: mp.sin(w * u) * mp.e ** (k * u) * phi(u), mp.linspace(-30, 30, 61))
        print(f" quad k={k}: {mp.nstr(v, 5)}")
    print(" ||f||^2 =", mp.nstr(0.5 * (1 - mp.e ** (-2 * mp.pi ** 2 / s2)), 12))


def part2():
    print("\n== 2. rigorous lower bound on leakage  L_lb(t) = |<f,e_t>|^2/||f||^2 ==")
    print("   (values below ~1e-20 are numerical noise of the double-precision quadrature)")
    ts = np.array([0.5, 1, 2, 5, 12])
    print(" s2 \\ t " + "  ".join(f"{t:8}" for t in ts))
    for s2 in (0.3, 0.6, 1.0, 1.5, 2.0):
        print(f" {s2:4}   " + "  ".join(f"{v:8.1e}" for v in lower_bound(s2, ts)))


def part3(s2=0.3, N=14):
    print(f"\n== 3. cross-check s2={s2}, N={N}: L_lower <= L <= 1-S_N and L <= Taylor bound ==")
    alpha, beta = lanczos_from_moments(s2, N + 8)
    b = np.sqrt(beta[1:N + 2])
    print(" T_inf partial sum  sum_(n<=22) 1/(2 b_n) =", np.sum(1 / (2 * np.sqrt(beta[1:23]))).round(4))
    phi = lambda u: np.exp(-u * u / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    ts = np.array([0.02, 0.05, 0.1, 0.2, 0.5])
    du = 4e-7
    psi = np.zeros((N + 1, len(ts)), complex)
    gram = np.zeros((N + 1, N + 1))
    for u in chunks(-8.0, 13.5, du):
        x = np.exp(u)
        wt = phi(u) * du
        P = [np.ones_like(x), (x - alpha[0]) / b[0]]
        for n in range(1, N):
            P.append(((x - alpha[n]) * P[n] - b[n - 1] * P[n - 1]) / b[n])
        P = np.array(P)
        gram += (P * wt) @ P.T
        psi += (P * wt) @ np.exp(-1j * np.outer(ts, x)).T
    print(" orthonormality  max|Gram - I| =", np.abs(gram - np.eye(N + 1)).max())
    S = np.cumsum(np.abs(psi) ** 2, axis=0)
    Llb = lower_bound(s2, ts)
    print("   t     L_lower      1-S_N      Taylor B(t)    chain ok?")
    for j, t in enumerate(ts):
        m = np.arange(1, 400)
        B = np.exp((2 * m * np.log(t) + (s2 * 2) * m * m - 2 * gammaln(m + 1)).min())  # M_2m = exp(2 s2 m^2)
        up = 1 - S[N, j]
        print(f" {t:5.2f}  {Llb[j]:.3e}  {up:.3e}   {min(B,1):.3e}     {Llb[j] <= up + 1e-9 and up <= B + 1e-9}")
    print(" S_N(t) for N=2,4,..,14:")
    for j, t in enumerate(ts):
        print(f"  t={t}: " + " ".join(f"{S[n, j]:.5f}" for n in (2, 4, 6, 8, 10, 12, 14)))


if __name__ == "__main__":
    part1()
    part2()
    if "--fast" not in sys.argv:
        part3()
