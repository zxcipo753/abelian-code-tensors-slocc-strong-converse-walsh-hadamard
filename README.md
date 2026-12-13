# Two-Error Stability for Abelian Code Tensors, Multipartite SLOCC Strong Converses and Rate Separations, and a Sharp Walsh–Hadamard Rank Phase Transition

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485) (corresponding author)  
Preprint 1.1.0 · 2026-12-13

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Code and matrix checks](verify.py) · [Multipartite checks](verify_multipartite_separation.py)

A successful branch applies one product of local linear maps with copies grouped at each party. Its success probability can be arbitrarily small. We measure the quality of the normalized output by squared overlap $F$. All logarithms are binary. The exact, vanishing-error and subexponential-overlap rates maximize the limiting number of target copies per source copy under exact output, $F\to1$ and $-\log F=o(n)$, respectively, where $n$ counts target copies.

## Results

1. **Two-error stability.** For the indicator $Y$ of a subgroup of a finite abelian product or any affine coset, Theorem 1 bounds the loss of Gaussian cut value in $Y=Z+L+G$. The mixed bound assumes even $D\ge2$, $B\ge0$, $Q\ge1$, entrywise grids $Z\in D^{-B}\mathbb Z$ and $G\in D^Q\mathbb Z$, and $\log(1+3\epsilon)+B/(B+Q)<1$ with relative Frobenius error $\epsilon$. A free tilting parameter is available. For $G=0$ the grids are unnecessary.
2. **Exponential fidelity converse.** Theorem 2 proves $P_k(X)+\Delta(S)\log(1/F(X,Y))\ge H_C(x)$ with optimal coefficient for uniform bounds over code targets. For each dimension and field, real or complex, one averaged functional additive on tensor products works simultaneously for every test.
3. **The square and an MDS code.** For odd prime powers $q$, the source $A_q+2B_q$ and the code on $(a,b,a+b,a+2b)$ have all seven cut ranks and all one-party marginals in common. Under equal-copy conversion, $F\le(2q^{1-\sqrt2})^n$, with exponential decay for $q\ge7$. The entropy-dominance proposition shows why this price obstruction cannot arise from code sources, their weighted disjoint direct sums or products of these sources if the source dominates the code target in entropy across every cut.
4. **Transposed matching sums.** Write $A_q,B_q,C_q^\times$ for the pairings $12\mid34$, $14\mid23$, $13\mid24$. Take $X=A_q+\lambda B_q$ and $Y=C_q^\times+\lambda B_q$ with any fixed nonzero complex $\lambda$. For every $q=2^L$ with integer $L\ge2$, the two approximate rates coincide at $R_a$ and fidelity decays exponentially above it. An arbitrary finite nonzero catalyst returned exactly in tensor product with the actual output leaves all three rates unchanged, even when it varies with copy numbers. Along $q=2^L$ with integer $L\to\infty$, after taking the copy limits, the exact and approximate rates in both directions tend to $1/\sqrt2$ and $(1+|\lambda|^2)/(\sqrt2+|\lambda|^2)$, respectively. The [weight-two example](https://github.com/xingzhicn/four-party-tensor-conversion) and its [exact large-alphabet limit](https://github.com/xingzhicn/mathematical-conjectures/blob/main/problems/02-multipartite-entanglement.md) are due to `xingzhicn`.
5. **Every number of parties from four onwards.** Splitting the bits of register 1 gives full-rank bidirectional separations at every order, including odd orders. The local dimensions can differ. For fixed $k\ge4$ and fixed $\lambda\ne0$, the same limits hold with $h=\lfloor\sqrt L\rfloor$ bits per additional party. At $\lambda=2$, $h=2$ and $L=100(k-3)$ the exact rate is at most $101/(99\sqrt2)<8/11$, while the approximate rate is at least $8/11$. Table 2 gives smaller certificates for $k=5,6,7,8$.
6. **Even cycles.** For alternating side matchings and an antipodal target term on $2r$ sites, the sharp CAT(0) ratio is $\kappa_{2r}=r$ for odd $r$ and $\sqrt{(r-1)^2+1}$ for even $r$. For fixed $r\ge2$ and fixed $\lambda\ne0$, replacing $\sqrt2$ by this ratio in the four-party limits gives the forward limits. For $r\ge3$ the source has a deficient contiguous-half cut.
7. **Walsh–Hadamard rank.** For order $2^k$ and modulus $2^q$, the exact minimum at zero norm error is $\sum_{0\le j<q}\binom{k}{j}$ with zero terms for $j>k$. At fixed linear slack around $q=k/2$, sublinear denominator exponent and relative error bounded away from one, the minimum goes from exponentially small relative rank to linear rank. The mixed-error critical window remains open.

For the four-party pair, all cuts have full rank precisely outside $\{0,1,-1,-q,-1/q\}$. The one-body entanglement polytopes agree after transposition. With labels fixed they differ for every $q\ge3$ and coincide for $q=2$ exactly when $\lambda\ne0,-1$.

### Certified four-party gaps

Both directions satisfy the following strict bounds. The entries enclose estimates on rates. Optimal finite rates and minimal alphabets remain open.

| Alphabet | Weight | Exact rate below | Approximate rate above | Comparison |
| ---: | ---: | ---: | ---: | --- |
| 16 | 32 | 0.979137067 | 0.987501447 | $V_4$ and $G_X$ |
| 4,096 | 2 | 0.768149025 | 0.781433520 | $V_{12}$ and $G_B$ |
| 262,144 | 2 | 0.790295815 | 0.791022337 | $U_{18}$ and $G_+$ |

## Mathematical inputs

Section 1.1 identifies the external theorems used in Sections 2–8, including the ordinary spectral geometry of [Euclidean geometry in the asymptotic spectrum of tensors](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf) and the modular flats, boundary estimate and exact code formula of [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf). The arguments assume no arithmetic conjecture or adelic transfer theorem. The quadrilateral and polygon comparisons are proved from triangle comparison. Section 10 proves the Walsh–Hadamard theorem independently of both preprints.

## Reproducing the finite checks

Both programs use only the Python 3.8+ standard library. Run from this directory. Tectonic may fetch TeX packages on the first build. The bibliography is embedded in the source.

```sh
python3 verify.py
python3 verify.py --mode primary
python3 verify.py --mode independent
python3 -O verify.py

python3 -I verify_multipartite_separation.py
python3 -I -O verify_multipartite_separation.py
python3 -I -OO verify_multipartite_separation.py
PYTHONHASHSEED=42 python3 verify_multipartite_separation.py

tectonic main.tex
```

All four invocations of each program produce byte-identical JSON for that program with `"status":"PASS"`. The two name lists are disjoint, giving **127 distinct named negative controls**.

| Program | Count field | Coverage |
| --- | --- | --- |
| [verify.py](verify.py) | `controls_rejected` = 66 | Subgroups, decoding orders, signed contractions, character averages, square and MDS cuts, word and bin probabilities, the original integer comparison, quadrilaterals and small matrix lifts. Primary and independent modes use different algorithms for key checks. |
| [verify_multipartite_separation.py](verify_multipartite_separation.py) | `negative_count` = 61 | Four-party and split ranks, Gaussian-integer Grams, orthogonal expansions, local projections, finite filters, Euclidean and tree comparisons, extremal polygon coordinates, and outward rational intervals for Tables 1 and 2. |

The multipartite program performs 840 real four-party cut checks (826 distinct parameter, tensor and cut combinations). At $q=2$, the coefficient pairs $(q,-1)$ and $(2,-1)$ coincide for both tensors and all seven cuts. The program counts 97,408 basis assignments in 86,852 projection outcomes, summed over the tested instances. Each exclusive bin box is one outcome and can contain several basis assignments.

The filter tests check normalization at zero and scalar suppression at every integer $1\le k\le n$. They cover the three selected triples $(n,b',D)=(40,1,20),(80,2,42),(120,4,73)$ and certify the degrees prescribed by (33) for $(40,1,20),(80,2,37),(120,4,58),(400,1,84)$. The two lists share the first triple. For $(n,d')=(80,39)$ and $(400,85)$, where $d'=D+b'\le n/2$, the program checks the truncated product-map bound (34) by integer cross-multiplication for each $B\in\{1,4,16^8\}$.

Section 11 explains the interval method. These programs check finite witnesses. The spectral inputs, general orbit-closure arguments, polynomial cost bound, CAT(0) gluing proof and asymptotic rates are established analytically or by cited theorems.
