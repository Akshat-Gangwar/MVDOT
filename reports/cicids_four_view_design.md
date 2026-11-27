# CICIDS2017 four-view MvDOT design (Stages 1 and 2)

## Paper-supported components and reference behavior

The unchanged reference model has independent per-view autoencoders, a shared
mapping and common cluster centers, per-view sample-to-barycenter transport,
and posterior-derived cross-view semantics. Its two-view evaluator chooses the
view with the lowest total transport cost, computes a sparse cross-view plan,
uses row or column conditional plan weights to realign the non-reference view,
and uses inverse transport-cost weights to fuse common embeddings.

The reference matching approximation constructs candidates from forward and
reverse top-k edges of `G_left @ G_right.T`, adds deterministic random
derangement support to make balanced uniform marginals feasible, and assigns
direct/three-hop/disconnected topology proxies. Its loss is the negative
log-posterior-overlap expectation under the transport plan, scaled by
unaligned_count / batch_count and weighted by `2 * r_i * r_j`. Known aligned
rows are excluded. This retains the implementation's documented correction
to the sign ambiguity in the printed semantic objective; it is not a claim
that the paper resolves that ambiguity.

## Four-view training matching extension

`matching/four_view_matching.py` enumerates the six unordered pairs exactly
once and solves them sequentially. Each call makes a detached sparse plan and
then evaluates the negative log overlap on live posterior tensors, so model
gradients reach the posteriors while the discrete candidate selection and OT
plan are treated as fixed. The common Boolean anchor mask removes all aligned
rows before candidate construction. Local row indices in the remaining
arrays are merely coordinates for sparse computation; equality of two such
indices receives no prior or label as a known correspondence.

Default raw pair coefficients use the reference's reliability-product form
`2 * r_i * r_j`, then normalize to sum to one over eligible positive-weight
pairs. Reliability is the inverse per-view transport cost when supplied by
the caller. Explicit coefficient maps are also supported. Pairs with fewer
than two unaligned observations or zero coefficient are skipped and
diagnosed. If no positive eligible coefficient remains, the loss is a finite
zero scalar. If a solver fails, its normalized coefficient is not redistributed;
the failure and zero contribution remain visible in diagnostics.

Sparse candidate storage is O(Nk) per pair, and only one pair's support and
plan are retained at a time. Top-k scoring uses a temporary chunk-by-N score
block, so peak score memory is O(CN), with C the configured chunk size; time
for all six pairs remains O(6 N^2 K) for K cluster dimensions. There are no
six retained N-by-N matrices. At N=10,000 this bounds memory to sparse edge
arrays and a chunk score block, though the all-pairs score arithmetic is still
substantial. Fallback derangements prove sparse marginal feasibility but are
not semantic evidence. Non-direct same-component support edges retain the
reference's approximate three-hop cost rather than exact shortest paths.

Pair diagnostics include candidate count, feasibility, Sinkhorn convergence,
row/column marginal residuals, normalized weight, loss contribution, and
runtime. Sparse log-domain Sinkhorn stops when both maximum absolute marginal
residuals meet the configured tolerance; an iteration cap may return a
nonconverged plan, which is explicitly diagnosed.

## Four-view inference extension

`evaluation/four_view_inference.py` picks the minimum total
sample-to-barycenter transport-cost view. It solves only the three incident
pair plans, sequentially. All embeddings are checked to share the model's
common dimension D. A left-reference plan uses row-conditional weights to map
the right embeddings to left row order; a right-reference plan uses
column-conditionals in the reverse direction. The reference embedding itself
is included directly. Aligned rows are fused in their shared manifest order;
unaligned rows fuse the reference and each successfully realigned view using
inverse transport-cost view weights renormalized over successful views. There
is no extra embedding L2 normalization. Predictions are nearest shared center
to the fused embedding and do not consult labels.

This star inference rule is an explicit four-view extension. Independently
estimated pair plans need not agree around cycles, and this procedure does
not impose cycle consistency. The paper/reference implementation does not
specify this four-view fusion rule. If fewer than two unaligned rows exist,
there is no feasible balanced sample-matching problem; inference uses the
reference view alone on those unaligned rows and records that fallback.

## CICIDS graph-memory implementation

The CICIDS smoke runner uses `losses/four_view_graph.py`; the original dense
`losses.paper_objectives.graph_laplacian_loss` remains unchanged. Sparse graph
construction applies the same squared-Euclidean `torch.cdist`, diagonal
exclusion, per-row k smallest selection, finite directed-neighbor median
scale with the same `1e-8` floor, directed-union symmetrization, exponential
weights, and zero diagonal as the dense reference. It stores each undirected
edge once. For a symmetric zero-diagonal W, it evaluates the same normalized
quadratic form as `sum_i z_i * (D-W)z_i / N` using
`sum_{i<j} W_ij ||z_i-z_j||^2 / N`. Graph selection and weights are detached;
the latent differences stay live for gradients. Row-wise distance blocks and
edge-wise quadratic chunks replace dense N-by-N storage. Floating-point
reduction order can differ slightly from dense matrix multiplication; focused
tests compare support, weights, losses, and gradients against the old formula,
including tied points, disconnected graphs, and no-edge input.

At N=10,000, float32 dense distances and weights would each be about 381 MiB
per view. The sparse construction's distance temporary is at most
`graph_chunk_size x N` (about 19.5 MiB at 512 rows), while the symmetrized
kNN graph stores O(Nk) edges. With k=10, there are at most 100,000 undirected
edges per view; at D=128, latent edge differences are about 49 MiB per view
before autograd overhead. This is an analytical estimate, not a measured
10,000-row peak. The main 10,000-row smoke remains unrun pending resource
review.

## Remaining ambiguities and choices

- The paper does not prescribe a four-view aggregation of pairwise losses or
  pair coefficients. Normalizing the six reference-style coefficients to sum
  to one avoids multiplying objective scale by six; this is an explicit
  extension.
- The differentiable status of the matching plan is not fully settled by the
  paper description. Here candidate support and transport plan are detached,
  and the live posterior overlap carries gradients. This is a deliberate
  stop-gradient approximation and differs from any interpretation that
  differentiates through Sinkhorn.
- Graph discretization, fallback support, and the three-hop topology proxy
  remain implementation approximations inherited from the reference.
- Pairwise plans are solved independently. Training uses all six; inference
  uses a reference star. Neither yields guaranteed cycle-consistent matches.
- The printed semantic objective has a sign ambiguity documented by the
  reference code. This adapter follows the code's negative log-overlap loss.
- CICIDS has four independently standardized feature spaces. The loader
  returns only four feature tensors and the common Boolean anchor mask; it
  never loads or returns labels, sample IDs, or hidden row mappings.
- `datasets/noisymnist.pt` is a separate tracked-but-missing artifact used by
  the original NoisyMNIST dataset/training path. The CICIDS adapter, four-view
  model, matching, inference, smoke runner, and CICIDS tests do not reference
  or load it; its absence is unrelated to CICIDS development.

These implementations run and are testable, but their existence is not a
claim of exact paper fidelity.
