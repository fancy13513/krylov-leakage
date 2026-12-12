"""
Leakage of the Krylov chain for Freud weights  w(x) = exp(-|x|^a).

For a<1 the moment problem is indeterminate and the (absolutely continuous) weight is NOT
N-extremal, so  S_N(t) = sum_{n<=N} |phi_n(t)|^2  is expected to stay below 1 as N -> infinity.
a=1 is the determinate control.  S_N is monotone in N (Bessel), i.e. a LOWER bound on sum|phi_n|^2.

Usage:  python src/freud_leakage.py            (about a few minutes, ~1 GB RAM peak)
"""
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln


def half_measure(a, R, panel, ng=16):
    """Composite Gauss-Legendre in r, |x| = r**(1/a); only x>0 is stored (measure is even)."""
    xg, wg = leggauss(ng)
    edges = np.arange(0, R + panel / 2, panel)
    lo, hi = edges[:-1][:, None], edges[1:][:, None]
    r = (0.5 * (hi - lo) * xg[None, :] + 0.5 * (hi + lo)).ravel()
    wr = (0.5 * (hi - lo) * wg[None, :]).ravel()
    x = r ** (1.0 / a)
    w = wr * np.exp(-r) * (1.0 / a) * r ** (1.0 / a - 1.0)
    return x, w / w.sum()


def run(a, N, R, panel, ts):
    x, Wf = half_measure(a, R, panel)
    sw = np.sqrt(Wf)
    V = np.zeros((N + 1, len(x)))
    V[0] = sw
    b = np.zeros(N + 2)
    for n in range(N):                       # Lanczos with a_n = 0 and full reorthogonalisation
        v = x * V[n] - (b[n] * V[n - 1] if n > 0 else 0)
        same = [k for k in range(n + 1) if (k - (n + 1)) % 2 == 0]   # same parity only
        for _ in range(2):
            for k in same:
                v -= (V[k] @ v) * V[k]
        b[n + 1] = np.linalg.norm(v)
        V[n + 1] = v / b[n + 1]
    b = b[1:N + 1]
    out = {}
    for t in ts:
        c, s = np.cos(x * t), np.sin(x * t)
        psi = np.array([(V[n] @ (sw * c)) if n % 2 == 0 else -1j * (V[n] @ (sw * s)) for n in range(N + 1)])
        out[t] = np.cumsum(np.abs(psi) ** 2)
    return b, x.max(), out


def taylor_bound(t, log_moment_2m, mmax=4000):
    """Proposition 2:  L(t) <= min_m t^{2m} M_{2m}/(m!)^2 ; log_moment_2m(m) = ln M_{2m}."""
    m = np.arange(1, mmax)
    lg = 2 * m * np.log(t) + log_moment_2m(m) - 2 * gammaln(m + 1)
    return float(np.exp(lg.min())), int(m[lg.argmin()])


if __name__ == "__main__":
    cfgs = [  # a, N, R, panel, times
        (1.0, 60, 260, 0.02, (0.5, 1.0, 2.0)),
        (0.75, 60, 290, 0.02, (0.1, 0.2, 0.5, 1.0)),
        (0.5, 40, 240, 0.0125, (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)),
    ]
    for a, N, R, panel, ts in cfgs:
        b, xmax, res = run(a, N, R, panel, ts)
        # support check: 2*b_N must stay well below x_max, otherwise b_n 'saturate' (truncation artefact)
        print(f"\n=== a={a}: b_10={b[9]:.1f}  b_N={b[-1]:.1f}  2b_N/xmax={2*b[-1]/xmax:.3f}  "
              f"sum_(n<=N) 1/(2b_n)={np.sum(1/(2*b)):.4f}")
        for t, S in res.items():
            ks = [k for k in (10, 20, 30, 40, 60) if k <= N]
            print(f" t={t:5}: " + "  ".join(f"S_{k}={S[k]:.6f}" for k in ks))
        sys.stdout.flush()

    # robustness against the integration cut-off R (a=0.5)
    print("\n--- robustness (a=0.5): R=240 vs R=290 ---")
    for R in (240, 290):
        b, xmax, res = run(0.5, 40, R, 0.0125, (0.2, 1.0))
        print(f" R={R}: b_40={b[-1]:.2f}  S_40(0.2)={res[0.2][40]:.7f}  S_40(1.0)={res[1.0][40]:.7f}")

    # sanity: psi_0(t) for exp(-|x|) is 1/(1+t^2)
    x, W = half_measure(1.0, 260, 0.02)
    print("\n--- sanity (a=1): psi_0(t) vs 1/(1+t^2) ---")
    for t in (0.5, 1.0, 2.0):
        print(f" t={t}: {np.sum(W*np.cos(x*t)):.8f}  vs  {1/(1+t*t):.8f}")

    # Proposition 2 upper bound for a=1/2:  M_{2m} = (4m+1)!
    print("\n--- Taylor upper bound on leakage, a=0.5 (M_2m=(4m+1)!) ---")
    for t in (0.005, 0.01, 0.02, 0.05):
        B, m = taylor_bound(t, lambda m: gammaln(4 * m + 2))
        print(f" t={t}: B={min(B,1):.3e} (m*={m})   -ln(B)*t={-np.log(B)*t:.4f}")
