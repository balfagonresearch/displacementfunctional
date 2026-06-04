# displacement-functional

Reproducibility code for the manuscript

> **The displacement functional for quantum Markov semigroups:
> a Cramér–Rao bound, a sharp classification, and relaxation anisotropy**
> Christian Balfagón — ORCID [0009-0003-0835-5519](https://orcid.org/0009-0003-0835-5519)
> (submitted to *Journal of Mathematical Physics*)

This repository contains a single self-contained script that reproduces
**every** numerical statement in the paper. Each claim is checked against the
value quoted in the manuscript with an explicit tolerance; the script returns
a nonzero exit code if any check fails.

## Contents

| File | Description |
|------|-------------|
| `reproduce_numerics.py` | Self-contained verification of all numerical claims (27 checks). |
| `displacement_functional_jmp.tex` | Manuscript source (REVTeX 4-1). |
| `displacement.bib` | Bibliography. |
| `figure_displacement.pdf` | Figure 1 (vector, used by the manuscript). |
| `figure_displacement.png` | Figure 1 (raster preview). |
| `LICENSE` | MIT License. |

## Requirements

The script was run and verified with the following exact versions:

| Package | Version |
|---------|---------|
| Python  | 3.12.3  |
| NumPy   | 2.4.4   |
| SciPy   | 1.17.1  |
| SymPy   | 1.14.0  |

Any reasonably recent NumPy/SciPy/SymPy should work; the versions above are
the ones used for the values reported in the paper.

```bash
python3 -m pip install "numpy>=2.0" "scipy>=1.13" "sympy>=1.13"
```

## Running

```bash
python3 reproduce_numerics.py
```

Expected final line:

```
SUMMARY: 27/27 checks passed
```

The script prints a `[PASS]/[FAIL]` line per claim, grouped by the
corresponding result in the manuscript (Prop. 2.5, moment hierarchy,
Prop. 3.2, Thm 4.5 classification, Lemma 4.3, Thm 4.4, Lemma 5.1,
Thm 5.2 / Prop 5.3, driven-qubit theorem, Prop. 6.1). It exits
`0` on full success and `1` if any check fails, so it can be used directly in
continuous integration.

## What is verified

- **Prop. 2.5** — moment identities `r0 = ∫ Σ dt`, `J = ∫ t Σ dt`, and the
  operational bound `⟨t⟩_Σ ≥ 1/λ(0)`.
- **Prop. 3.2** — the cubic correction coefficient `−1/72` (symbolic).
- **Thm 4.5 (classification)** — the necessity witness (the reset generator
  `L_γ ρ = γ(σ tr ρ − ρ)` violates `J·Σ ≥ r0²` for a state with `M3 ≠ 0`
  whenever `(d,σ) ≠ (2,I/2)`) and the per-generator counterexample (a
  primitive detailed-balance generator at `σ = I/4` with Hadamard-type
  eigenmodes, for which `T(v_k,v_k,·) ≡ 0` to all orders and the bound holds
  for all states even though `(d,σ) ≠ (2,I/2)`).
- **Lemma 4.3** — the entropy-profile monotonicity chain (monotone
  l'Hôpital rule): `w cosh w − sinh w > 0`, `sinh 2a/(sinh 2a + 2a)`
  increasing, and `h(0⁺) = 2`.
- **Thm 4.4** — the non-perturbative qubit bound `J·Σ ≥ r0²` (single-mode
  reference values and a worst case over 1500 random trajectories).
- **Lemma 5.1** — strong-coupling averaging: operator error `O(1/h)`,
  commutant quadratic form `O(1/h²)`, generic quadratic form `O(1/h)`.
- **Thm 5.2 / Prop 5.3** — anisotropy bounds (lower bound `λ_min/λ_max`,
  qubit value `2/3`, finite-h convergence, and the non-universality of
  `2λ_min/(λ_min+λ_max)`).
- **Driven-qubit theorem** — thermal-qubit coherent infimum `→ 2/3`.
- **Prop. 6.1** — the MLSI displacement bound `J ≤ r0/(2α)`.

## License

Released under the MIT License (or specify your preferred license here).

## Citation

If you use this code, please cite the manuscript above. A `CITATION.cff`
entry can be added once the DOI is assigned.
