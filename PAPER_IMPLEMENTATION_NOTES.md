# MvDOT paper-grounded implementation notes — final bundle

This package is an implementation of the method described in the supplied 18-page manuscript, with explicit choices where the manuscript is under-specified and explicit corrections where printed equations are internally inconsistent. It is **not** the authors' unpublished source code, and exact numerical reproduction cannot be guaranteed from the paper alone.

## Paper components implemented

- Independent four-linear-layer encoder/decoder pairs per view; reconstruction-only warm-up using Eq. (27).
- Spherical k-means initialization from concatenated view latents, with normalized cluster centers and uniform initial barycenter masses (Eq. (28)).
- One shared fully connected mapping into the common space.
- Squared-Euclidean sample-to-center costs and entropy-regularized Sinkhorn transport to a shared barycenter with per-view source and common target marginals (Eqs. (29)–(30)).
- Latent-space graph Laplacian regularization in the manifold loss (Eq. (30)).
- A separate center update derived from the explicit fixed-plan transport-cost derivative, followed by unit-norm projection (Eqs. (31)–(32)).
- Barycenter mass update as printed in Eq. (33); it is a fixed point if the exact target marginals in Eq. (29) are imposed.
- Gaussian anchor affinities, a sparse bipartite cross-view graph, graph-hop topological penalties, sparse entropy-regularized sample matching, and negative log cluster-overlap semantic guidance (Eqs. (34)–(37), with the sign correction noted below).
- Full-un­aligned-pool matching state refreshed at the start of every joint-training epoch. The global sparse matching matrix is held fixed within that epoch; the live side's posterior receives gradients in minibatch updates, while the opposite-view posterior cache is detached. This is an explicit memory-feasible alternating approximation, not fully differentiable global end-to-end Sinkhorn.
- Full-dataset transport and reference-view selection for inference, sparse global matching of unaligned samples, soft realignment, reliability-weighted view fusion, and nearest-center clustering (Algorithm 1).

## Deliberate choices and limitations

1. **Graph discretization is not specified in enough detail.** The manuscript describes BFS on a discretized cross-view affinity graph but does not provide its edge-selection rule. This implementation uses the union of top-k anchor-affinity edges in both directions.
2. **The exact semantic discrepancy matrix is not explicitly defined.** The implementation normalizes Gaussian anchor affinities into posteriors, defines agreement by their dot product, and sets semantic discrepancy to one minus this overlap.
3. **Exact graph hop distances are infeasible over all pairs at this scale.** Candidate graph edges have their direct one-hop distance. For a non-direct support edge, this implementation uses a three-hop proxy when endpoints share a connected component, and the maximum penalty otherwise. This is documented approximation, not an exact BFS distance for every candidate pair.
4. **Global matching in training is alternating.** The full-pool sparse `P` and cached posteriors are refreshed once per epoch, then held fixed as the encoder/mapping weights are updated in batches. The live view posterior is differentiable, but the full-pool Sinkhorn solve is not differentiated through. This avoids dense full-dataset autograd memory use. Do not describe this as fully end-to-end differentiation through global `P`.
5. **The mass-update equations conflict.** Eq. (29) fixes each plan's column sums to `pi`. Aggregating these constrained column masses and normalizing returns `pi`, so Eq. (33) cannot adapt the masses in exact arithmetic. The code does not silently substitute unbalanced OT or invent a different estimator; it implements the stated update and records its fixed-point behavior.
6. **Equation (35)'s printed sign conflicts with the prose and total minimization.** Minimizing positive `log(overlap)` would encourage lower overlap. The code uses negative log overlap, so minimizing the loss maximizes cluster-level agreement, consistent with the described intent.
7. **Equation (31) is consistent; centers use only Eq. (31)–(32).** With `tau_k * s_k = sum_{v,i} T_ik h_i`, the shorthand `2 * tau_k * (c_k - s_k)` equals the explicit `2 * sum_{v,i} T_ik * (c_k - h_i)` (an earlier revision of these notes wrongly called it inconsistent). The code uses the explicit form, then projects centers to unit norm. Section 4.4 and Algorithm 1 also say `F_b` is optimized by backpropagating the full loss `L`; this implementation instead excludes centers from Adam and updates them only with the fixed-plan transport gradient. That is a deliberate deviation.
8. **Mini-batch reductions and graph construction require choices.** Reconstruction is per-view mean squared error; the graph Laplacian is a weighted k-NN graph computed within the current training batch. The paper writes the reconstruction objective as squared Frobenius norms but does not fully spell out stochastic reduction details, and the graph's exact construction is not fully specified.
9. **Initialization/bandwidth details are implementation choices.** The shared linear map starts at the identity by default (item 13); `--mapping-init default` gives PyTorch's default linear initialization. The paper does not give the Gaussian anchor-affinity bandwidth `sigma`. `--posterior-bandwidth mean` (the default and original choice) uses each center's mean cost over all samples; `--posterior-bandwidth plan` uses the transport-weighted mean cost of the mass assigned to each center. Either is estimated from the full pool and held fixed within each training epoch. In the original 80-epoch run with `mean`, `Lsm` sat at `0.5 * ln(10)`, the value for uniform posteriors, so the semantic matching term carried almost no signal. Posterior entropy is now logged (`ln K` means uniform).
10. **Dataset is an explicit approximation.** `datasets/noisymnist.pt` is the project's constructed MNIST/noisy-view variant. This package supports a configurable aligned rate and permutes the unaligned portion. It does not claim the generated view exactly matches the paper authors' NoisyMNIST preprocessing. The standard NoisyMNIST is different: Wang et al. (2015) pair each rotated digit with a *different* same-class image plus uniform noise. That file can be converted with `prepare_mat_views.py` (`NOISYMNIST_SETUP.md`), but no run has used it yet.
11. **Reproducibility settings.** The CLI defaults are project defaults selected from or around the paper's reported value ranges, not a claim that one set of values is the authors' exact NoisyMNIST configuration. Keep seeds, aligned rate, CLI config, code revision, and dataset-generation parameters with every result.
12. **Reference view selection is unstable when view costs tie.** Evaluation follows Algorithm 1 and picks the minimum-transport-cost view, but it also reports `acc/nmi/ari_ref{v}` for every reference choice from the same matching solve. In the original 80-epoch run every high-ACC epoch used view 0 as reference, and every ~32% epoch used view 1.
13. **`F_m` starts at the identity (`--mapping-init identity`, the CLI default).** Eq. (28) fits the centers on `Z`, but every cost uses `H = F_m(Z)`. With PyTorch's default random init of `F_m`, the Eq. (28) centers do not describe `H` at all: on CUB after warm-up, nearest-center assignment on `H` put 579 of 600 samples in one cluster (ACC 13%), against 61% on `Z`. Identity init keeps Eq. (28) literal and makes the centers valid for `H` when joint training starts. `--mapping-init default` reproduces older runs.
14. **Known aligned pairs enter `L_sm` (`--paired-prior on`, the CLI default).** Eq. (35) as printed sums over unpaired samples only, and earlier revisions gave aligned pairs no matching loss. Then nothing ties a sample's view-0 and view-1 cluster assignments together, and at aligned rate 1.0 `L_sm` is exactly zero. But Sec. 5.4.1 says `L_sm` "benefits from available paired priors", and Table 4 shows removing `L_sm` at aligned rate 1.0 drops CUB ACC from 87.33 to 69.17. Aligned pairs are therefore treated as identity matches with the same negative log overlap and `2 W_m W_n` weight (`paired_prior_matching_loss`). On CUB at rate 1.0 with `plan` bandwidth this raised ACC from about 61% to 80% for seed 42, but seeds 1 and 2 gave 48% and 52% (see item 18).
15. **Standard benchmark data.** `datasets/prepare_mat_views.py` converts the community `.mat` files to the `.pt` layout. It reads three layouts: an `X` cell with `gt`; `X1..XV` with `Y`; and NoisyMNIST's train/tune/test split, which it concatenates. CUB (`cub_googlenet_doc2vec_c10.mat`, 600 x {1024, 300}, 10 classes) comes from the CPM-Nets Google Drive linked in github.com/hanmenghan/CPM_Nets. The files are sorted by class, so rows are shuffled once (seed 0) before the first-rows-are-aligned split, and each feature is min-max scaled; the paper does not state its preprocessing. CUB needs a much longer warm-up than the NoisyMNIST default: 10 epochs is only 20 steps at batch 256, and 200 epochs were used.
16. **Label-only matching diagnostics.** Evaluation also reports `acc_view{v}_only` (each view clustered alone), `matching_same_label_mass` (share of matching mass on same-label pairs; chance is `1/K`), and `true_pair_cluster_agreement` (whether the two views of an unaligned sample get the same cluster). Labels are only scored, never used in training.
17. **Stacked Eq. (28) init splits centers by view.** After warm-up on CUB, the two views' `Z` lie in orthogonal cones (cosine between view mean directions -0.02; mean cross-view cosine -0.01), with norms about 6 against unit-norm centers. Spherical k-means on the row-stacked `Z` therefore gives 7 centers made only of view-0 samples and 3 only of view-1 samples, so ACC right after init is about 30% even though k-means on the warm-up latents themselves gives 74% (view 0), 54% (view 1) and 76% (concatenated). Tried and not adopted: `--center-init reference` (k-means on one view; the cosine heuristic picks the narrow text view), `--view-norm on` (per-view BatchNorm on `Z`) and `--sphere-common on` (unit-norm `H`). All are off by default.
18. **Single-seed results are unreliable; use k-means restarts.** With one random k-means init the same configuration gave 80.2 / 47.9 / 52.3 ACC at rate 1.0 for seeds 42 / 1 / 2. `--kmeans-restarts 10` (k-means++ seeding, keep the tightest of 10 runs) raised the 3-seed mean from 60.1 to 70.4 at rate 1.0 and from 45.3 to 56.4 at rate 0.5. Compare settings only by means over at least 3 seeds.
19. **Tuning knobs outside the paper.** `--paired-weight` (multiplier on the paired-prior term, effectively at most about 0.25 at rate 0.5 because of the `2 W_m W_n` factor and the batch share), `--bandwidth-scale` (multiplies `sigma^2`; the paper gives no value) and `--rec-weight` (multiplier on `L_rec`, whose size depends on feature preprocessing the paper does not state). All default to 1.0, which is the paper's Eq. (38).
20. **Training length.** 400 joint epochs did not help. At rate 1.0 ACC plateaus near the 100-epoch value, and at rates 0.5 and 0.0 it falls steadily after about epoch 50-100.
21. **Paired center init (`--center-init paired`), the main fix.** This replaces Eq. (28) and is not in the paper. Each view's warm-up `Z` is clustered separately by spherical k-means. View-1 cluster `pi(a)` is matched to view-0 cluster `a` by a Hungarian assignment on the co-occurrence counts of the known aligned pairs; no labels are used. With no aligned pairs, the match comes from cluster geometry instead (2-opt over center-cosine matrices). Center `a` is `normalize(c0_a + c1_pi(a))`. Because the two views' latents lie in nearly orthogonal subspaces (item 17), each sample's nearest center is decided by its own view's cluster, so every center starts as one class in both views, and fused inference behaves like concatenation. On CUB (5 seeds: 42 and 1-4, `--kmeans-restarts 10`, `plan` bandwidth, otherwise defaults, mean of the last 10 of 100 epochs), ACC / NMI / ARI were (paper Table 3 in brackets):
    - rate 1.0: 82.9±5.7 / 77.6±4.5 / 69.1±7.6 (87.33 / 79.87 / 74.89);
    - rate 0.5: 79.5±5.7 / 74.8±4.9 / 65.5±7.3 (77.67 / 73.08 / 62.35);
    - rate 0.0: 72.0±5.8 / 68.9±4.0 / 57.8±4.9 (67.00 / 62.51 / 49.14).

    At rate 0.0 the geometry-based correspondence is wrong: same-label matching mass is 8.2%, below the 10% expected by chance. That result therefore comes from keeping view 0's clusters intact, not from cross-view matching.
22. **Any number of views.** The pipeline is no longer two-view only:
    - `PaperAlignedRateDataset` reads a `views` list. View 0 keeps its row order, and every other view gets its own derangement of the unaligned rows, so no two views stay paired by accident. Items are `(views, labels, aligned, index)`.
    - Training builds one full-pool sparse matching per view pair and sums the pair losses with weight `2 W_m W_n`, as in Eq. (36). For 5 views that is 10 pairs.
    - Evaluation realigns each non-reference view to the reference through their pair matching (Algorithm 1). It then fuses all views with the inverse-transport-cost weights and scores every reference choice.
    - The paired center init matches every view's clusters to a reference view. The reference is the view whose clusters agree best with the others on the aligned pairs.

    With two views, the random draws and every code path are unchanged. A 3-epoch CUB run reproduced the earlier per-epoch ACC, NMI and matching diagnostics exactly; losses matched to float rounding.
23. **Caltech-5V, the unseen check.**
    - **Data:** `Caltech-5V.mat` from github.com/bianjt-morning/MCMC (MFLVC's `X1..X5` + `Y` layout). It has 1400 samples, 7 classes of 200 each, and views of 40 (WM), 254 (CENTRIST), 1984 (HOG), 512 (GIST) and 928 (LBP) features, matching the paper's Table 1. It was converted with the same min-max scaling and seed-0 shuffle as CUB.
    - **Settings:** frozen from CUB (`--center-init paired --kmeans-restarts 10`, `plan` bandwidth, batch 256, 200 warm-up and 100 joint epochs), with no further tuning.
    - **Results, seed 42 only** (ACC / NMI / ARI, paper Table 3 in brackets):
      - rate 1.0: 92.35 / 86.99 / 84.64 (89.36 / 83.27 / 80.29);
      - rate 0.5: 85.98 / 76.68 / 73.07 (89.21 / 79.80 / 78.60); ACC was still rising at epoch 100;
      - rate 0.0: 52.59 / 42.41 / 24.30 (86.57 / 76.49 / 74.14).
    - **Matching works here, unlike on CUB.** At rate 0.5, 41.5% of matching mass falls on same-label pairs, against 14% by chance.
    - **Reference points** (k-means on each raw view, ACC): WM 45.0, CENTRIST 54.9, HOG 84.7, GIST 61.4, LBP 60.6, all views concatenated 84.4. A single view (HOG) is enough to come close to the paper's 86.6 at rate 0.0.
24. **Rate-0.0 initialization without pairs (`--unpaired-init`).**
    - **Why the default fails:** without aligned pairs, `geometry` (the default) matches clusters across views by 2-opt over center-cosine matrices, anchored on view 0. On the warm-up latents this pairing is at chance: 10% of clusters on CUB, and 0-43% (mostly near the 14% chance level) on Caltech-5V. On Caltech-5V, view 0 (WM) is also the weakest view, so the summed centers mix wrong clusters.
    - **Two alternatives were tested** on seeds 42, 1 and 2 (ACC / NMI / ARI):

      | `--unpaired-init` | CUB | Caltech-5V |
      |---|---|---|
      | `geometry` (default) | 74.9 / 70.7 / 60.2 | 52.6 / 42.4 / 24.3 (seed 42 only) |
      | `silhouette` | 54.0±29.3 / 52.6 / 39.3 | 65.0±5.5 / 54.2 / 37.9 |
      | `stacked` | 58.1±9.0 / 57.9 / 42.8 | 65.3±13.5 / 52.7 / 45.8 |

      `silhouette` keeps only the clusters of the view with the highest cosine silhouette. `stacked` is Eq. (28).
    - **The silhouette pick:** on warm-up latents it found the strongest view in each case probed (Caltech-5V: HOG, silhouette 0.463; CUB: the image view). The tightness and Davies-Bouldin scores got CUB wrong. During training, though, one CUB seed picked the text view (0.434 against 0.423).
    - **Single-view centers break CUB.** With centers from one view only, the other view's samples start equidistant from every center, and ACC after epoch 1 was 15-16% even when the right view was picked.
    - **Neither alternative wins on both datasets, so `geometry` stays the default.**
25. **Rate-0.0 limitation (decision; see item 29, which revises it).** Without aligned pairs, this implementation does not reliably recover cross-view correspondence. Starting points are not enough: with `silhouette`, Caltech-5V reaches about 81% ACC after epoch 1 on two seeds, and joint training erodes it to about 65%. CUB at rate 0.0 does well (72.0) only because the image view's clusters survive training, not because of cross-view matching (item 21). This is reported as a limitation. The likely direction for a fix is the rate-0 training dynamics, for example keeping the anchor view's clustering stable while the other views adapt, not the initialization.
26. **Final ablation protocol (`scripts/run_final_ablation.sh`).**
    - **Seeds:** fresh seeds 5-9. Seeds 42 and 1-4 were used for development decisions and are excluded.
    - **Configs:**
      - `base`: Eq. (28), one random start;
      - `restarts`: Eq. (28) with 10 k-means++ restarts (CUB only);
      - `full`: paired init, 10 restarts, `geometry` fallback.
    - **Shared settings:** identity `F_m`, paired priors, `plan` bandwidth, batch 256, 200 warm-up and 100 joint epochs, `--no-checkpoint`.
    - **Coverage:** CUB and Caltech-5V at rates 1.0, 0.5 and 0.0.
    - **Output:** per-run metrics and logs in `experiments/diagnostics/final_20261104/`.
    - **CUB results (2026-11-27).** Run with `bash scripts/run_final_ablation.sh cub`. All 45 runs completed, in about 15 minutes with 15 runs in parallel. ACC / NMI / ARI, mean ± std over seeds 5-9, each run the mean of its last 10 of 100 epochs:

      | Rate | Paper | base | restarts | full |
      |---|---|---|---|---|
      | 1.0 | 87.33 / 79.87 / 74.89 | 65.0±10.5 / 65.8±8.3 / 49.9±12.0 | 73.9±3.5 / 72.8±3.5 / 60.7±5.0 | **82.2±4.0** / 78.0±2.8 / 69.9±4.3 |
      | 0.5 | 77.67 / 73.08 / 62.35 | 50.9±13.4 / 52.0±11.8 / 34.0±16.4 | 58.1±6.4 / 58.3±5.4 / 42.9±6.3 | **79.6±4.9** / 74.1±4.2 / 65.4±5.8 |
      | 0.0 | 67.00 / 62.51 / 49.14 | 50.6±18.0 / 49.5±17.1 / 31.3±22.2 | 57.0±0.5 / 57.1±1.5 / 40.9±1.3 | **73.3±4.2** / 69.3±3.2 / 58.1±4.4 |

      - **The development-seed estimate held.** On these untouched seeds, `full` gives 82.2 / 79.6 / 73.3 ACC, against 82.9 / 79.5 / 72.0 on the development seeds 42 and 1-4. The 4-5 point optimism warned about earlier did not show up.
      - **Each step helps at every rate.** Restarts add 7-9 ACC points over `base` and cut its seed spread (std 10-18 down to 0.5-6). The paired init adds a further 8-22 points.
      - **The matching works at rate 0.5 only.** With `full`, same-label matching mass is 50.7% at rate 0.5, against 10% chance. At rate 0.0 it is 9.8%, so the rate-0.0 gain still comes from preserving view 0's clusters (view-0-only ACC 74.1), as in item 25.
      - Caltech-5V was not rerun on fresh seeds: it would take about 6 hours. Its results remain the seed-42 runs in item 23.

27. **Oracle matching diagnostic (`--oracle-matching`, not a valid result).**
    - **What it does:** trains `L_sm` on the true correspondences of the unaligned samples (from the dataset's `view_indices`) instead of the learned matching. It uses ground truth, so it is an upper bound on what better matching could give, never a result to report as the method's.
    - **Results** (ACC / NMI / ARI, `full` settings, mean of the last 10 of 100 epochs):

      | Setting | Paper ACC | Ours | Oracle |
      |---|---|---|---|
      | CUB 0.5 (seeds 5-9) | 77.67 | 79.6±4.9 | 81.3±4.4 / 76.3±3.9 / 67.9±5.3 |
      | Caltech-5V 0.5 (seed 42) | 89.21 | 85.98 | 91.1 / 83.8 / 81.6 |
      | Caltech-5V 0.0 (seed 42) | 86.57 | 52.59 | 70.7 / 56.0 / 47.0 |

    - **Reading:** on CUB, matching is not the limit (under 2 points of headroom). On Caltech-5V at rate 0.5 the whole gap to the paper is the matching. At rate 0.0 perfect matching closes only about half the gap; the rest is cluster correspondence and fusion.
    - Metrics and logs: `experiments/diagnostics/oracle_20261127/`.
28. **Matching extensions (`--cycle-consistency`, `--match-filter`), not in the paper.**
    - **Cycle consistency (needs 3 or more views):** Eqs. (34)-(36) solve each view pair independently. Each edge (i, j) of pair (m, n) is rescored by its agreement with the two-step paths through every other view p, mean_p (A^{mp} A^{pn})_{ij}, with A the row-stochastic matchings; new score = direct weight x cycle score.
    - **Mutual filter:** `L_sm` trains only on mutual best matches (weight 1); samples without one drop out of `L_sm` for that epoch.
    - Both are post-processing of the per-epoch matching in `refine_matchings`; labels are never used. New label-only diagnostics: `train_matching_purity` (share of trained weight on same-label pairs) and `train_matching_coverage`.
    - **Pilot, Caltech-5V rate 0.5, seed 42** (ACC / NMI / ARI; purity and coverage averaged over the last 10 epochs):

      | Config | ACC / NMI / ARI | Purity | Coverage |
      |---|---|---|---|
      | neither (item 23) | 86.0 / 76.7 / 73.1 | (eval mass 0.42) | 100% |
      | cycle only | 85.9 / 76.0 / 72.7 | 0.59 | 100% |
      | mutual only | 85.8 / 76.6 / 73.0 | 0.36 | 73% |
      | both | 87.4 / 78.7 / 75.4 | 0.61 | 38% |

    - **Decision:** single seed, and +1.4 ACC is within seed noise; even perfect matching (item 27) leaves under 2 points above the paper here. Both stay off by default and are not claimed as an improvement. Metrics and logs: `experiments/diagnostics/matching_fixes_20261208/`; runner `scripts/run_matching_pilot.sh`.
29. **Rate-0.0 fix: stability anchor (`--unpaired-init anchor --unaligned-prediction anchor`), not in the paper.**
    - **Diagnosis:** the anchor view's own clustering was never what failed. On Caltech-5V at rate 0.0, HOG alone stayed at 83-89% ACC through training, but the fused prediction (Algorithm 1) averages in the other views through a cross-view matching that sits at chance (14% same-label mass), which drags it to 15-60%. This corrects item 25's guess that training erodes the anchor.
    - **Anchor choice:** the view whose spherical k-means is most stable across 8 random starts (mean pairwise ARI), label-free. On raw features it picks the best view on both datasets (CUB image 0.753 vs text 0.570; Caltech-5V HOG 0.777), where cosine silhouette picks the wrong one on both. Other views' clusters are matched to the anchor by centre geometry for the starting centres.
    - **Prediction:** unaligned samples are predicted from the anchor view alone; the anchor is also the evaluation reference view. The other views still train through every loss.
    - **Freezing the anchor (`--freeze-anchor on`) was tried and dropped.** It holds ACC at its epoch-1 value (seed 42: Caltech-5V 78.6, CUB 73.3), i.e. plain k-means on the warm-up anchor, and loses CUB's training gain. With fusion left on, freezing gave chance-level ACC (15.5).
    - **Held-out results, rate 0.0, seeds 5-9** (ACC / NMI / ARI, mean ± std, each run the mean of its last 10 of 100 epochs; `full` settings plus the two flags):

      | Dataset | Paper | Before (item 26 / item 23) | Stability anchor |
      |---|---|---|---|
      | CUB | 67.00 / 62.51 / 49.14 | 73.3±4.2 / 69.3±3.2 / 58.1±4.4 | **74.4±3.7** / 70.5±3.0 / 59.2±4.2 |
      | Caltech-5V | 86.57 / 76.49 / 74.14 | 52.59 / 42.41 / 24.30 (seed 42) | **78.0±7.0** / 67.9±6.8 / 62.7±9.1 |

    - The anchor was the image view on all 5 CUB seeds and HOG on 4 of 5 Caltech-5V seeds (seed 5 picked GIST and still reached 79.6). Caltech-5V per seed: 79.6, 79.1, 87.3, 67.7, 76.5.
    - **Reading:** one setting now works on both datasets (before, `geometry` worked on CUB only). Caltech-5V gains about 25 points but stays 8.6 below the paper, and CUB's change is within noise. This works around the missing cross-view correspondence (it predicts from one view) rather than solving it.
    - Metrics and logs: `experiments/diagnostics/rate0_anchor_20261208/` (`heldout/`, `dev_s42/`, `dev_s42_freeze/`, and the first silhouette/freeze pilots in `pilot_silhouette_freeze/`); runner `scripts/run_rate0_anchor.sh` (`EXTRA="--freeze-anchor on"` for the frozen variant).

## Checks performed for this bundle

- `python -m py_compile` on the main model, objectives, transport solver, trainer, evaluator and CLI.
- `python -m pytest tests -q` (2026-12-08): 96 passed, 1 skipped. Since 2026-11-27 this adds tests for the oracle matching, cycle consistency, the mutual filter, the stability anchor and anchor prediction. This includes tests for the paired and silhouette center inits, three-view training and evaluation, independent per-view unalignment, and both `.mat` layouts. The original bundle had 12 unittest tests.
- One end-to-end CLI run on a 48-sample synthetic two-view dataset: warm-up, global matching refresh, two minibatch updates, evaluation, metrics CSV and checkpoint all completed. Matching marginal errors were below `1e-7` in that run.

The build environment did not have the user's actual Windows project or RTX 5050 available. The full 70,000-sample/80-epoch run was not executed here. Run the small integration test in your project before committing to a full training job.
