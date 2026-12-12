"""
Even/odd truncations of the q^{-1}-Hermite Krylov chain  b_n^2 = (q^n - 1)/(q - 1)   (omega = 1).

Reproduces the C_K values of the (p,q)=(1,q) chain in arXiv:2611.32694 (Table I) and computes
  * the leakage of the mixture measure  mu = (mu_0 + mu_inf)/2 :   L(t) = (1 - Re<psi_e|psi_o>)/2
  * the one-site-shift relation between the two evolutions (Section 5 of NOTE.md).
Usage:  python src/qinv_hermite_mixture.py
"""
import numpy as np

q = 1.3


def evolve(Nsite, ts):
    n = np.arange(1, Nsite)
    b = np.sqrt((q ** n - 1.0) / (q - 1.0))
    J = np.diag(b, 1) + np.diag(b, -1)
    E, U = np.linalg.eigh(J)
    return {t: U @ (np.exp(-1j * E * t) * U[0, :]) for t in ts}, b


if __name__ == "__main__":
    ts = (1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)
    ev, _ = evolve(120, ts)
    od, bb = evolve(121, ts)
    n120, n121 = np.arange(120), np.arange(121)
    print(f"T_inf = sum 1/(2 b_n) (n<=120) = {np.sum(1/(2*bb)):.4f}   (arXiv:2611.32694 reports 2.51)")
    print("\n  t     C_K(even)  C_K(odd)   leakage L(t)    |<e|o>|   |<e_n|o_{n+1}>|  |<e|(-1)^n o>|")
    sg = (-1.0) ** np.arange(120)
    for t in ts:
        pe, po = ev[t], od[t]
        ce, co = np.sum(n120 * np.abs(pe) ** 2), np.sum(n121 * np.abs(po) ** 2)
        ov = np.vdot(pe, po[:120])
        L = 0.5 * (1 - ov.real)
        shift = abs(np.vdot(pe[:-1], po[1:120]))
        flip = abs(np.vdot(pe, sg * po[:120]))
        print(f"{t:5.1f}  {ce:9.4f}  {co:9.4f}   {L:12.6f}   {abs(ov):8.4f}   {shift:10.4f}      {flip:10.4f}")
    t = 3.0
    pe, po = ev[t], od[t]
    print(f"\nt=3: even-site probability: psi_even-trunc {np.sum(abs(pe[0::2])**2):.4f}, "
          f"psi_odd-trunc {np.sum(abs(po[0::2])**2):.4f};  norms {np.linalg.norm(pe):.6f}, {np.linalg.norm(po):.6f}")
