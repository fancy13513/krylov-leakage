# krylov-leakage

**Probability leakage of the Krylov chain for non-extremal spectral measures** (research note, draft).

When the Lanczos coefficients grow super-linearly (Σ1/bₙ < ∞) the moment problem behind the Krylov chain is
indeterminate. Existing treatments describe the dynamics as a self-adjoint extension, i.e. a boundary condition
at infinite Krylov index (reflection). This note points out that this picture covers only the discrete
**N-extremal** spectral measures. A smooth (absolutely continuous) spectral function is never N-extremal, and then
the Krylov amplitudes satisfy

    Σₙ |φₙ(t)|² < 1   for some t,

i.e. operator weight leaks out of the Krylov space (net absorption at n = ∞, not reflection).

* `NOTE.md` : the note (in Chinese): propositions and proofs, numerical evidence, literature check, limitations.
* `src/`     : reproduction scripts (Python, numpy / scipy / mpmath).
* `results/` : the outputs of the scripts exactly as used in the note.

## Status and caveats (please read)

* **Unreviewed draft, written with AI assistance (Claude, Anthropic).** The proofs are short and use classical
  theorems (M. Riesz density theorem, orthogonal complements, Fourier uniqueness), but have not been checked by
  anyone else.
* **Novelty is not established.** The condition "polynomials are dense in L²(μ)" already appears as an assumption in
  the literature (e.g. arXiv:2611.25634, appendix B; arXiv:2409.04156). Nothing found so far quantifies what happens
  when it fails, but the literature search was limited (see NOTE.md §6). Read those two papers before claiming priority.
* **Physical relevance is open.** Realising a super-linear Lanczos growth needs spectral tails heavier than
  exponential; local many-body systems do not have them.
* One case (Freud weight exp(−|E|^{3/4})) is numerically inconclusive.
* The "one-site shift" observation in NOTE.md §5 is a numerical fact without an explanation, and does not hold at all times.

## Main results (details and proofs in `NOTE.md`)

| | |
|---|---|
| Prop. 1 | Σₙ\|φₙ(t)\|² = ‖Π_Z e^{-iEt}‖² (Z = closure of polynomials in L²(μ)); equals 1 for all t iff μ is determinate or N-extremal; otherwise < 1 on a non-empty open set of t |
| Prop. 2 | leakage L(t) ≤ min_m t^{2m} M₂ₘ/(m!)², i.e. smaller than any power of t as t → 0 |
| Cor. 3 | for μ = (μ₀+μ∞)/2: L(t) = ½(1 − Re⟨ψᵉ\|ψᵒ⟩), exactly; up to 99.8 % leakage in the q⁻¹-Hermite chain (q = 1.3) |
| Prop. 4 | log-normal measure: f(x) = sin(π ln x/σ²) is orthogonal to all polynomials ⇒ rigorous lower bound; ≥ 19 % leakage at σ² = 2, t = 1 |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/qinv_hermite_mixture.py      # seconds        -> results/qinv_hermite_mixture.txt
python src/freud_leakage.py             # several min    -> results/freud_leakage.txt   (~1 GB RAM)
python src/lognormal_lowerbound.py      # several min    -> results/lognormal_lowerbound.txt
python src/lognormal_lowerbound.py --fast   # skip the direct Bessel cross-check
```

Tested with Python 3, numpy 2.5, scipy 1.18, mpmath 1.3. Numerics use double precision except for the
moment-to-Lanczos step of the log-normal example (300 digits). Values of the lower bound below about 1e-20
are quadrature noise and should not be quoted.

## Related work

* Osunmusanmi, *Krylov dynamics of deformed oscillator chains: localization, ballistic spreading, and indeterminacy*, arXiv:2611.32694
* Murugan, Van Zyl, Watanabe, *Spectral topology and universal Krylov dynamics*, arXiv:2608.07258
* Classical: M. Riesz (1923); Akhiezer, *The Classical Moment Problem*; B. Simon, *The classical moment problem as a self-adjoint finite difference operator* (1998)

## License

No license has been chosen yet. Add one before publishing (e.g. MIT for code, CC BY 4.0 for the note).
