# What the code says about each `\TD` in the manuscript

Every entry below was read off the implementation or measured with the commands
named. Line references are to `../Math26_FNO_segm_stability/Math26-fno-segm-stab.tex`.

Russian version: [`paper-todo-answers.ru.md`](paper-todo-answers.ru.md), which is
the fuller of the two.

Three kinds of entry:

- **Answer** — the code settles it; paste the fact into the paper.
- **Measured** — a number produced by a command in this repository.
- **Discrepancy** — the manuscript and the implementation disagree. These need a
  decision from the authors, not a copy-paste.

---

## §2.5 FEM implementation details (`\TD` at line 290)

**Answer.**

| Question | Value |
|---|---|
| (i) element type | P1: linear triangles, 2 displacement DOF per node (`fem/assembly.py`) |
| (ii) mesh generation | gmsh via pygmsh, from the polygon of the 100 resampled contour points, target element size 1000 px (far larger than the nucleus, so gmsh falls back on the vertex spacing) |
| (ii) mesh size | ~900 nodes and ~1700 triangles per pair for B1; exact per-run values are in `data/derived/pairs/<seq>/meta.json` under `mesh` |
| (iii) linear solver | originally a **dense least-squares solve of the Lagrange-multiplier (saddle-point) system**. This repository defaults to eliminating the Dirichlet rows and factorising the remaining SPD system with `scipy.sparse.linalg.spsolve`. The two agree to 1e-4 px and the sparse path is ~7× faster. `--fem-solver dense_saddle` restores the original. |
| (iv) Poisson ratio | **ν = 0.4**. `E = 100000` was passed but cancels, as §2.3 already states. |
| (v) interpolation to pixels | `scipy.interpolate.griddata`, linear, `fill_value = 0`, on a **1-based** pixel grid (`np.arange(1, W+1)`), which matches the +1 offset applied when contour pixels are converted to coordinates. |

**Discrepancy — which mask is Ω.** §2.3 says Ω is "the region enclosed by the
nucleus mask of the reference frame". The code meshes the **moving** frame: for a
pair `(i, j)` the domain is frame `j` and the datum carries its contour onto
frame `i`. The field is backward, as the function name `ff_get_shape_bckwrd`
implies. Either correct §2.3 or say explicitly that the problem is posed on the
moving frame.

---

## §2.6.1 Training objective, γ and intensity handling (`\TD` at line 320)

**Answer.**

- **γ = 0.001** (`alpha` in the original `new_loss_train.py`).
- **Intensity "normalisation" is not a normalisation.** Before the MSE, the warped
  image is aligned to the reference by a per-sample **affine fit** `a·I + b`, with
  `a`, `b` from a closed-form least-squares solution. So the term is invariant to
  any affine change of brightness between frames. Equation (7) should say this.
- **Interpolation for `I∘φ`**: bilinear `grid_sample`, `align_corners=True`,
  zero padding outside the frame.
- Raw frames are divided by their maximum to land in [0, 1]; that is the only
  other scaling.

---

## §2.7 / Table 1 Architectures and training (`\TD` at line 387)

**Measured** (`cellreg identify`, and `count_parameters`):

| Paper row | Architecture | Params | γ | in ch. |
|---|---|---|---|---|
| FNO (small) | FNO, modes 16×16, width 32, 6 layers | 1.59 M | 0 | 2 |
| FNO (large) | FNO, modes 32×32, width 32, 4 layers | 4.21 M | 0 | 2 |
| FNO + intensity (small) | FNO, modes 16×16, width 32, 6 layers | 1.59 M | 1e-3 | 2 |
| FNO + intensity (large) | FNO, modes 32×32, width 32, 6 layers | 6.31 M | 1e-3 | 2 |
| U-NO | UNO, modes 24×24, width 64, 6 layers, `uno_out_channels=[64]×6`, `uno_scalings=[[1,1]]×6` | 14.40 M | 0 | 2 |

Optimiser Adam, lr 1e-3, no scheduler, no weight decay, batch size 16, MSE loss.
Checkpoint selection was by best validation loss for the U-NO and intensity runs,
and by fixed epoch interval for the plain FNO runs.

**Discrepancy — "FNO (small)" and "FNO + intensity (small)" are the same
architecture.** They differ only in γ. The table implies two different models.

**Discrepancy — a fourth intensity variant exists and is not described.** The old
`exp_results_intensety/` holds a 3-input-channel FNO (boundary x, boundary y,
image) with γ = 0, i.e. intensity as an *input*, not as a loss term. It is
`fno_intensity_channel` here. It is not in the paper. Either add it or drop it.

**Not recoverable: the number of epochs and the seed.** Nothing in the old tree
records them. The results come from **single runs**; there were no repeats, so the
sentence the revision plan asks for ("if the reported errors come from a single
run, say so") is required.

---

## §2.8 Sensitivity quotient (`\TD` at line 407)

**Answer.**

- (i) The reported deviation is the **numerator only**. It is not divided by
  ‖δ‖. Section 2.8 should say the figures report ‖A(u₀+δ) − A(u₀)‖ at a fixed
  perturbation family, not the quotient.
- (ii) The norms are pixel-grid averages over the **whole frame**, not restricted
  to the nucleus. (`--inside-mask-only` computes the masked version here, if you
  prefer to report that instead.)
- (iii) Yes — FEM **is** recomputed on the perturbed masks. Each operator is
  compared against its own field on the clean masks, so both see the same δ.

---

## §2.9 The k–α construction (`\TD` at line 480)

**Answer.**

- (i) Yes: `α = (k − c)/c'` is derived from a prescribed `k`. `k` is the free
  parameter, `α` is the descriptor. (`perturb.alpha_for_k`)
- (ii) `k` is in **pixels**, on the same scale as `c`. Nothing in the code
  justifies `k = 3` over any other value; it sits in the middle of the observed
  `c` range (0.9–3.5 px), so the honest statement is that it was chosen to be
  comparable to the observed positional mismatch.
- (iii) `α < 0` occurs exactly when the prescribed `k` falls below the family's own
  `c`, so it says the chosen severity is below that family's natural magnitude.
  It is an artefact of prescribing `k`, not a property of the perturbation.

**Discrepancy — the tangent normalisation.** Eq. (11) writes
`c'ᵢ = (cᵢ₊₁ − cᵢ₋₁)/(2h)` with `h` the arc-length step. The original code does
divide by `h`, so the equation is right — but `h` is recomputed per contour, and
the published `c'` values were computed after **nearest-neighbour re-matching** of
the two contours, not at equal index. Nearest-neighbour matching ignores
tangential slip and gives `c` about 10% smaller. This repository defaults to the
index matching that Eq. (10) describes; `--matching nearest` reproduces the
published numbers.

Measured (`cellreg severity`, run `severity-all`: stored masks, index matching,
mean over the four sequences):

| Label | Family | c [px] | c' [–] | α at k=3 |
|---|---|---|---|---|
| N−3 | normal | 3.001 | 0.017 | 0.08 |
| N−2 | normal | 1.984 | 0.018 | 62.0 |
| N−1 | normal | 1.073 | 0.013 | 178.1 |
| N+1 | normal | 1.084 | 0.015 | 161.3 |
| N+2 | normal | 1.998 | 0.020 | 55.5 |
| N+3 | normal | 3.018 | 0.018 | −0.57 |
| T1 | trigonometric, low | 1.919 | 0.064 | 17.4 |
| T2 | trigonometric, low | 1.965 | 0.069 | 15.2 |
| T3 | trigonometric, high | 3.483 | 0.103 | −4.55 |
| T4 | trigonometric, high | 2.942 | 0.089 | 0.99 |
| NL1 | nonlinear | 2.616 | 0.073 | 7.9 |
| NL2 | nonlinear | 1.829 | 0.058 | 39.3 |
| NL3 | nonlinear | 0.965 | 0.029 | 98.2 |

The claim the paper actually needs holds cleanly: a normal offset barely turns the
tangents (c' ≈ 0.013–0.020) while a trigonometric warp turns them 5–7× more
(c' ≈ 0.064–0.103).

**The α ordering, however, is contaminated by the choice of k.** N±3 and T3 all
have c ≈ 3, so at k = 3 they land near α = 0 for that reason alone, not because of
their spectral content. And the ordering is *not* stable in k, contrary to §3.3:
α of N−1 runs from −2.4 to 268 over k ∈ {1,2,3,4} while α of T3 runs from −24 to
+5.3, and they cross. What is stable in k is the ratio c'/c, which does not depend
on k at all. Reporting c'/c instead of α would say the same thing without the
artefact.

**Discrepancy — the nonlinear families are ordered backwards.** Table 3 has NL1 to
NL3 increasing in strength (3 → 4 → 5 px). Measured on the stored masks they
*decrease*: c = 2.62 → 1.83 → 0.96 and c' = 0.073 → 0.058 → 0.029. Either the
labels are swapped or the tabulated parameters are not the ones used.

---

## §2.10 Perturbation families (Table 3)

**Discrepancy — the families are not what §2.9 describes.** The text presents the
trigonometric family as a coordinate warp `u(x,y) = (Aₓ sin(ωₓy+φₓ), A_y cos(ω_yx+φ_y))`
and the nonlinear family as a polynomial warp with coefficients `a₁x² + a₂xy + a₃y²`.
The implementation does neither. All three families displace the boundary **along
its normal** by thresholding the signed distance transform, `sdt ≥ −δ(x)`, and
differ only in how the scalar amplitude `δ` varies in space:

| Family | δ |
|---|---|
| normal offset | constant (morphological dilation/erosion with a disc) |
| trigonometric | sinusoid along a random orientation, plus harmonics and smooth noise |
| nonlinear | Gaussian-smoothed white noise with a prescribed correlation length |

There are no polynomial coefficients anywhere in the code, so the `U(−3·10⁻⁴, 3·10⁻⁴)`
row of Table 3 does not correspond to anything that ran. Also, `direction` is a
single global sign, so every perturbation expands or contracts the nucleus
everywhere — none of them is zero-mean along the boundary.

**Discrepancy — the Table 3 parameters do not reproduce the T3/T4 masks.**
Regenerating T3 from "max deviation 6 px, wavelength 64 px, 2 harmonics, noise 0.2"
gives a much milder perturbation than the stored T3 masks: U-NO's MSE response is
0.077 with the regenerated masks against 0.635 with the stored ones. Since T3/T4
carry the paper's whole robustness claim, either recover the real parameters or
report the perturbation by its measured severity (`c`, `c'`) instead of by the
generator's arguments.

---

## §3.1 Registration accuracy, Table 2

**Measured** — `cellreg eval-landmarks`, run `table2-legacy-checkpoints`.

The **FEM row reproduces exactly**: I 5.77, B 4.61, L 4.28, mean 4.89.
(The manuscript prints B1's B as 8.34 where the computation gives 8.30; the column
means are unaffected at two decimals.)

The **learned-operator rows do not reproduce exactly**, because the old tree does
not record which checkpoint produced the published table. With the best available
candidates:

| Model | I | B | L | mean | paper mean |
|---|---|---|---|---|---|
| FEM | 5.77 | 4.61 | 4.28 | **4.89** | 4.89 |
| U-NO | 5.56 | 4.84 | 4.41 | **4.94** | 4.88 |
| FNO + intensity (small) | 5.84 | 4.56 | 4.39 | 4.93 | 5.02 |
| FNO + intensity (large) | 5.94 | 4.68 | 4.47 | 5.03 | 5.01 |
| FNO (small) | 6.12 | 4.82 | 4.81 | 5.25 | 5.14 |
| FNO (large) | 6.20 | 5.16 | 4.71 | 5.36 | 5.37 |

The qualitative story survives: U-NO ≈ FEM, both ahead of every FNO variant, and
U-NO better than FEM on inner points while worse on boundary and line points. The
exact numbers should be regenerated from a recorded run before submission.

---

## §3.1 Table 4, paired significance (stage E1.1)

**Measured** — `cellreg stats --reference uno`, run `stats-uno`.

**The independent unit is the sequence, not the frame.** Displacement fields are
composed along a sequence, so an error at frame `t` is carried into every later
frame; 145 frames of one sequence are one autocorrelated trajectory, not 145
samples. Pairing over frames is pseudo-replication. There are **four**
independent units, and a two-sided signed-rank test on four pairs cannot go
below p = 0.125 — so no difference between U-NO and FEM can be declared
significant on this data at all. `--cluster sid` (the default) resamples whole
sequences; `--cluster none` restores the naive per-frame behaviour.

| Comparison | Mean diff [px] | 95% CI (cluster bootstrap) | p | Reading |
|---|---|---|---|---|
| U-NO vs FEM | +0.046 | [−0.023, +0.106] | 0.25 | **indistinguishable** |
| U-NO vs FNO (large) | −0.428 | **[−0.730, −0.146]** | 0.125 | CI below zero: U-NO better |
| U-NO vs FNO (small) | −0.342 | [−1.045, +0.155] | 0.625 | inconclusive |
| U-NO vs FNO + intensity (large) | −0.120 | [−0.445, +0.185] | 0.875 | inconclusive |
| U-NO vs FNO + intensity (small) | +0.002 | [−0.134, +0.097] | 0.875 | indistinguishable |
| U-NO vs FNO + intensity channel | −0.163 | [−0.549, +0.198] | 0.625 | inconclusive |

For contrast, the same comparison pairing over frames (n = 435) reports
CI [−0.004, +0.095] and **p = 0.006**, i.e. "U-NO significantly worse than FEM".
Two orders of magnitude in p, and an opposite conclusion, from the same numbers.

### The aggregate measures nothing; the category split is the finding

+0.046 px is the residue of three larger, opposite-signed effects:

| Category | U-NO − FEM [px] | 95% CI (n = 4) | p |
|---|---|---|---|
| I, inner | **−0.246** | [−0.716, +0.113] | 0.625 |
| B, boundary | **+0.264** | [+0.002, +0.689] | 0.25 |
| L, line | **+0.120** | [−0.031, +0.229] | 0.25 |

Their unweighted mean is exactly the aggregate. Each is 3–6× larger than it.

### But the category split rests on one sequence

| | I | B | L |
|---|---|---|---|
| **B1** | **−0.930** | **+0.877** | −0.102 |
| B2 | +0.188 | −0.003 | +0.195 |
| B3 | −0.048 | +0.054 | +0.182 |
| B4 | −0.033 | +0.007 | +0.248 |

For I and B the whole effect is B1; B2 even has the opposite sign. The only
pattern consistent across most sequences is L, where U-NO is *worse* in B2, B3
and B4. So "U-NO is better inside and worse on the boundary" — which §4 calls
the most informative result — is one sequence out of four.

And B1 is exactly the sequence where the rasterisation defect drops 25 of 100
boundary samples (see the last section). "U-NO is worse on the boundary because
it smooths" and "U-NO is worse on B1's boundary because it was given a quarter
fewer boundary conditions" are not distinguishable on this data, and the second
is the simpler explanation.

### Usable wording

> The difference between U-NO and FEM in mean landmark error is 0.05 px. Treating
> the four sequences as the independent units, it is statistically
> indistinguishable from zero (95% CI [−0.02, +0.11]). We report this as the
> absence of a detectable difference rather than as attained parity.

> U-NO is more accurate than the FNO (large) variant: −0.43 px, 95% CI
> [−0.73, −0.15] by a bootstrap resampling whole sequences.

Not usable: "attains the accuracy of FEM" (an equivalence claim, untested),
"outperforms FEM" (wrong sign), "significantly" in any U-NO-versus-FEM sentence,
or the per-frame p-values of the first computation.

## §3.3 Robustness, Table 5

**Measured** — `cellreg robustness --operators fem uno --masks stored_only`,
run `robustness-stored`. Values are FEM minus U-NO, mean over the four sequences.

| Label | MSE diff | EPE diff | JDE diff |
|---|---|---|---|
| N±1…N±3 | +0.000…+0.005 | **−0.030…−0.048** | ≈0 |
| T1, T2 | −0.003…+0.000 | −0.034…−0.036 | −0.001…−0.002 |
| **T3** | **+0.379** | **+0.054** | −0.004 |
| **T4** | **+0.209** | **+0.022** | −0.004 |
| NL1–NL3 | −0.007…+0.002 | −0.032…−0.037 | −0.002…−0.004 |

**The paper's claim holds only for T3 and T4, and only for MSE and EPE.**
Three things to fix in §3.3:

1. For the normal-offset families the paper says the two operators "respond almost
   identically". By EPE, U-NO responds *more* (the difference is negative and about
   the size of its own spread). "Almost identically" is defensible for MSE only.
2. For T1, T2 and NL1–NL3 the paper already calls the differences inconclusive.
   That is correct, and the sign is mildly against U-NO.
3. The **Jacobian-determinant metric contradicts the other two** for exactly the
   families where the effect is claimed: JDE is negative for T3 and T4, i.e. U-NO
   distorts local area *more* than FEM under those perturbations. Figure 3's caption
   says positive means the learned operator responds less; that reading does not
   hold in the third panel. Either report JDE separately with its own interpretation,
   or drop it.

---

## §3.4 Computational cost, Table 6 (stage E1.3)

**Measured** — `cellreg runtime`, run `runtime-cpu`, Apple-silicon CPU, one
frame pair of B1, mean of 3 repeats of 10 pairs.

| Method | Preprocessing | Solve / inference | Batched (8) | Total |
|---|---|---|---|---|
| FEM | 4.3 ms | 57.9 ms | — | 62.2 ms |
| FNO (small) | 4.3 ms | 172.1 ms | 173.2 ms | 176.4 ms |
| U-NO | 4.3 ms | 357.3 ms | 350.8 ms | 361.5 ms |

**On CPU the FEM solve is about six times faster than U-NO inference.** Any claim
of a computational advantage for the learned operator must be qualified by hardware.
Re-run this on the GPU server before writing §3.4 — that is where the surrogate can
win, and the table needs both rows.

Note also that the FEM solve here is the fast sparse path. With the original dense
saddle-point solve it is ~380 ms, i.e. comparable to U-NO on CPU; if the paper wants
to compare against the FEM implementation *as published*, say which solver is meant.

---

## §2.11 Dataset facts (stage E1.6)

**Answer / measured.**

- **(i) Frame size varies by sequence** and is never a single `W×H`:
  B1 356×287, B2 512×512, B3 318×279, B4 304×322.
- **(ii) Pixel size in µm: not recoverable from the code or the data.** It has to
  come from the acquisition metadata. Every error in the paper is in pixels until
  then.
- **(iii) Frame counts are 42, 30, 42 and 35**, i.e. 149 frames — not "40–60 frames
  each" as §2.11 states. B2 (30) and B4 (35) are below 40.
- **How 2371 pairs arise.** All unordered within-sequence pairs give
  861 + 435 + 861 + 595 = **2752**. The training set built from them contains
  861 + 435 + 861 + **213** = 2370 pairs: generation for B4 stopped after 213 of its
  595 pairs. So the "2371" of the paper is the size of an **incomplete** dataset,
  and B4 is under-represented by a factor of three. This needs to be either stated
  or fixed by rebuilding (`cellreg build-pairs`, ~25 min).
- **(iv) The evaluation frames are the same frames the training pairs are built
  from.** With the random split, a frame appears in training and test pairs at once.
  This is the leak stage E1.4 exists to address; `--split frame_disjoint` and
  `--split loso` are implemented here.

---

## Figure 2 legend (`\TD` at line 741)

**Answer.** The legend is not merely unclear, it is **inverted**. In the original
`plot_errors_from_npz.py`, the curves labelled "Baseline Method" come from
`errors_model.npz` — the *neural* model — and those labelled "Our Method" come from
`errors_Python.npz` — the *FEM* solution. Regenerating the figure
(`cellreg figures error_curves`) fixes this along with the axis labels.

---

## Other things worth knowing

- **A bug in the original training loader.** `group_collate_fn` grouped a batch by
  sequence and then returned `collated_batches[0]`, discarding every group but the
  first. Whenever a batch spanned two sequences, part of it never produced a
  gradient. The effective batch size and epoch length were therefore both smaller
  than the nominal ones. This repository draws each batch from a single sequence
  instead. It means the published models were trained on less data per epoch than
  the configuration suggests — worth a sentence if the training details are
  reported in full.
- **Rasterisation silently drops a quarter of B1's Dirichlet data.** The boundary
  is written as `image[y, x]` but bounds-checked with the two dimensions swapped,
  as `x < H` and `y < W`. On a frame that is taller than it is wide, every contour
  sample whose row exceeds the width is discarded. Measured, per pair:

  | Sequence | Frame H×W | Samples lost of 100 |
  |---|---|---|
  | B1 Series015 | 356×287 | **25–26** |
  | B2 Series020-021 | 512×512 | 0 |
  | B3 Series036 | 318×279 | 3–8 |
  | B4 Series060 | 304×322 | 0 |

  So the neural operators received about 75 of B1's 100 boundary points, and B1 is
  also the sequence with the largest errors. The FEM reference is unaffected: it
  solves from the point list, not from the raster. This is therefore not just a
  defect but a **systematic handicap of the learned operators against FEM on B1**,
  and it is a plausible part of the U-NO–FEM gap on boundary and line points.

  The behaviour is preserved in `fem.operator.rasterize_boundary` so the released
  checkpoints see the inputs they were trained on. Fixing it requires retraining;
  doing so and reporting the change would strengthen the paper.
