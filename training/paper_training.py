import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.paper_evaluation import global_sparse_matching
from losses.paper_objectives import total_loss
from models.paper_mvdot import mean_posterior_entropy, normalize_rows, posterior_bandwidth
from ot.paper_sinkhorn import sinkhorn


def _batch_views(batch, device):
    views, _, aligned_mask, indices = batch
    views = [view.to(device=device, dtype=torch.float32) for view in views]
    return views, aligned_mask.to(device=device, dtype=torch.bool), indices.to(device=device, dtype=torch.long)


def warmup_autoencoders(model, loader, optimizer, device, epoch_count, max_batches=0):
    history = []
    for epoch in range(epoch_count):
        model.train()
        total = 0.0
        samples = 0
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            views, _, _ = _batch_views(batch, device)
            optimizer.zero_grad(set_to_none=True)
            _, reconstructions, _ = model.encode_views(views)
            loss = sum(
                torch.nn.functional.mse_loss(reconstruction, view)
                for reconstruction, view in zip(reconstructions, views)
            )
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * views[0].shape[0]
            samples += views[0].shape[0]
        row = {"warmup_epoch": epoch + 1, "reconstruction_loss": total / max(samples, 1)}
        history.append(row)
        print(f"Warm-up {epoch + 1}/{epoch_count} | reconstruction_loss={row['reconstruction_loss']:.6f}")
    return history


CENTER_INITS = ("stacked", "reference", "paired")


def _structure_correspondence(centers_left, centers_right, seed=0, starts=50):
    """Cluster correspondence without paired priors (Gromov-Wasserstein style).

    Finds the permutation pi minimising ||S_left - S_right[pi][:, pi]||^2, where
    S is each view's center-to-center cosine matrix, by 2-opt swaps from random
    starts. Only cluster geometry is used.
    """
    s_left = (centers_left @ centers_left.T).cpu().numpy()
    s_right = (centers_right @ centers_right.T).cpu().numpy()
    k = s_left.shape[0]
    rng = np.random.default_rng(seed)

    def cost(perm):
        return float(np.square(s_left - s_right[np.ix_(perm, perm)]).sum())

    best_perm, best_cost = np.arange(k), cost(np.arange(k))
    for _ in range(starts):
        perm = rng.permutation(k)
        current = cost(perm)
        improved = True
        while improved:
            improved = False
            for a in range(k):
                for b in range(a + 1, k):
                    perm[[a, b]] = perm[[b, a]]
                    candidate = cost(perm)
                    if candidate < current - 1e-12:
                        current, improved = candidate, True
                    else:
                        perm[[a, b]] = perm[[b, a]]
        if current < best_cost:
            best_perm, best_cost = perm.copy(), current
    return best_perm


UNPAIRED_INITS = ("geometry", "silhouette", "stacked")


def initialize_paired_centers(model, latent_views, aligned, seed=42, restarts=1, unpaired_init="geometry"):
    """Centers that are class clusters in every view at once.

    Each view is clustered separately by spherical k-means. Every other view's
    clusters are matched to a reference view's clusters from the known aligned
    pairs (Hungarian on their co-occurrence counts; no labels). Center a is the
    normalized sum of the matched per-view centroids. Because warm-up latents of
    different views occupy nearly orthogonal subspaces, a view-v sample's nearest
    center is then decided by its own view's cluster. The reference is the view
    whose clusters agree best with all others on the aligned pairs (view 0 on ties).

    Without aligned pairs, ``unpaired_init`` decides:
    "geometry" matches clusters to view 0 by center geometry (often no better
    than chance); "silhouette" uses only the clusters of the view with the
    highest cosine silhouette (label-free); "stacked" falls back to Eq. (28).
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import silhouette_score

    aligned_np = aligned.cpu().numpy().astype(bool)
    if not aligned_np.any() and unpaired_init == "stacked":
        model.initialize_spherical_kmeans(latent_views, seed=seed, restarts=restarts)
        print("Center init: no aligned pairs, stacked Eq. (28) spherical k-means")
        return
    if unpaired_init not in UNPAIRED_INITS:
        raise ValueError(f"unknown unpaired_init: {unpaired_init}")

    view_centers, view_labels = [], []
    for latent in latent_views:
        model.initialize_spherical_kmeans([latent], seed=seed, restarts=restarts)
        centers = model.centers.detach().clone()
        view_centers.append(centers)
        view_labels.append((normalize_rows(latent) @ centers.T).argmax(dim=1).cpu().numpy())
    k = model.num_clusters
    num_views = len(latent_views)

    def assignment(left, right):
        counts = np.zeros((k, k), dtype=np.int64)
        np.add.at(counts, (view_labels[left][aligned_np], view_labels[right][aligned_np]), 1)
        rows, perm = linear_sum_assignment(-counts)
        return perm, int(counts[rows, perm].sum())

    if aligned_np.any():
        agreement = np.zeros(num_views)
        for left in range(num_views):
            for right in range(num_views):
                if left != right:
                    agreement[left] += assignment(left, right)[1]
        reference = int(np.argmax(agreement))
        perms = [assignment(reference, v)[0] if v != reference else np.arange(k) for v in range(num_views)]
        source = f"{int(aligned_np.sum())} aligned pairs"
    elif unpaired_init == "silhouette":
        scores = [
            silhouette_score(normalize_rows(latent).cpu().numpy(), labels, metric="cosine")
            if np.unique(labels).size > 1 else -1.0
            for latent, labels in zip(latent_views, view_labels)
        ]
        reference = int(np.argmax(scores))
        with torch.no_grad():
            model.centers.copy_(view_centers[reference])
            model.masses.fill_(1.0 / k)
        print(f"Center init: no aligned pairs, clusters of view {reference} "
              f"(cosine silhouette {[round(float(s), 3) for s in scores]})")
        return
    else:
        reference = 0
        perms = [
            _structure_correspondence(view_centers[0], view_centers[v], seed=seed) if v else np.arange(k)
            for v in range(num_views)
        ]
        source = "cluster geometry"
    combined = sum(
        centers[torch.as_tensor(perm, device=centers.device)] for centers, perm in zip(view_centers, perms)
    )
    with torch.no_grad():
        model.centers.copy_(normalize_rows(combined))
        model.masses.fill_(1.0 / k)
    print(f"Center init: paired view clusters matched to reference view {reference} by {source}")


def initialize_barycenter(
    model, dataset, batch_size, device, seed=42, workers=0, max_init_samples=0, center_init="stacked", kmeans_restarts=1, unpaired_init="geometry"
):
    """Initialize the barycenter by spherical k-means (Sec. 4.2.1).

    "stacked" follows Eq. (28) and clusters the row-stacked Z of all views. When
    the warm-up latent spaces do not overlap, this splits centers by view rather
    than by class. "reference" clusters each view separately and keeps the view
    with the tightest clusters (highest mean cosine to its center), so every
    center is a semantic cluster of one view.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, drop_last=False)
    latent_views = [[] for _ in range(model.num_views)]
    aligned_parts = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        observed = 0
        for batch in loader:
            views, aligned_mask, _ = _batch_views(batch, device)
            if max_init_samples and observed >= max_init_samples:
                break
            if max_init_samples and observed + views[0].shape[0] > max_init_samples:
                keep = max_init_samples - observed
                views = [view[:keep] for view in views]
                aligned_mask = aligned_mask[:keep]
            latents, _, _ = model.encode_views(views)
            aligned_parts.append(aligned_mask)
            observed += views[0].shape[0]
            for index, latent in enumerate(latents):
                # Identity unless view_norm is enabled; keeps centers in the space F_m sees.
                latent_views[index].append(model.view_norms[index](latent).detach())
    model.train(was_training)
    if not latent_views or not latent_views[0]:
        raise RuntimeError("No samples were available for barycenter initialization")
    latent_views = [torch.cat(parts, dim=0) for parts in latent_views]
    if center_init == "stacked":
        model.initialize_spherical_kmeans(latent_views, seed=seed, restarts=kmeans_restarts)
    elif center_init == "reference":
        scores = [model.initialize_spherical_kmeans([latent], seed=seed, restarts=kmeans_restarts) for latent in latent_views]
        reference = int(np.argmax(scores))
        model.initialize_spherical_kmeans([latent_views[reference]], seed=seed, restarts=kmeans_restarts)
        print(f"Center init: reference view {reference} (cluster cosine {[round(s, 4) for s in scores]})")
    elif center_init == "paired":
        initialize_paired_centers(
            model, latent_views, torch.cat(aligned_parts), seed=seed, restarts=kmeans_restarts, unpaired_init=unpaired_init
        )
    else:
        raise ValueError(f"unknown center_init: {center_init}")
    model.project_centers_()


def build_joint_optimizer(model, learning_rate):
    """Adam optimizes encoders, decoders and F_m; centers use Eq. (32)."""
    parameters = [parameter for name, parameter in model.named_parameters() if name != "centers"]
    return torch.optim.Adam(parameters, lr=learning_rate)


def transport_center_gradient(centers, costs, plans):
    """Differentiate transport cost w.r.t. centers while holding plans fixed.

    This uses the explicit left-hand derivative in Eq. (31):
    2 * sum_{v,i} T[v,i,k] * (c[k] - h[v,i]). The printed shorthand on the
    equation's right-hand side is inconsistent with the paper's definition
    of s_k, so the explicit cost derivative is used.
    """
    if len(costs) != len(plans):
        raise ValueError("costs and plans must have the same length")
    objective = sum((plan.detach() * cost).sum() for plan, cost in zip(plans, costs))
    gradient = torch.autograd.grad(objective, centers, retain_graph=True, create_graph=False)[0]
    return gradient.detach()


def build_global_matching_state(
    model,
    dataset,
    batch_size,
    device,
    epsilon=0.1,
    graph_neighbors=10,
    matching_epsilon=0.1,
    sinkhorn_iterations=200,
    workers=0,
    bandwidth="mean",
    bandwidth_scale=1.0,
):
    """Refresh full-pool unpaired matching once per epoch.

    The model is evaluated over all samples to create a global posterior/affinity
    cache. Sparse matching is then solved over the complete unaligned pool. The
    resulting P is held fixed within the epoch while minibatches update the
    networks; minibatch posteriors remain differentiable on the live side of
    each loss. This avoids pretending that each minibatch is an independent
    sample-matching problem, while keeping the computation memory-feasible.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, drop_last=False)
    common_parts = [[] for _ in range(model.num_views)]
    aligned_parts = []
    index_parts = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch in loader:
            views, aligned_mask, indices = _batch_views(batch, device)
            _, _, common = model.encode_views(views)
            for view_index, representation in enumerate(common):
                common_parts[view_index].append(representation.detach())
            aligned_parts.append(aligned_mask.detach())
            index_parts.append(indices.detach())
    model.train(was_training)

    common = [torch.cat(parts, dim=0) for parts in common_parts]
    aligned = torch.cat(aligned_parts, dim=0)
    sample_indices = torch.cat(index_parts, dim=0)
    if sample_indices.numel() != len(dataset):
        raise RuntimeError("Global cache did not process the full dataset")
    if not torch.equal(sample_indices, torch.arange(len(dataset), device=device)):
        order = torch.argsort(sample_indices)
        common = [part.index_select(0, order) for part in common]
        aligned = aligned.index_select(0, order)
        sample_indices = sample_indices.index_select(0, order)

    with torch.no_grad():
        costs = model.transport_costs(common)
        n_total = common[0].shape[0]
        source_mass = torch.full((n_total,), 1.0 / n_total, dtype=common[0].dtype, device=device)
        plans = [
            sinkhorn(cost, source_mass, model.masses, epsilon=epsilon, iterations=sinkhorn_iterations)
            for cost in costs
        ]
        sigma2 = posterior_bandwidth(costs, plans, mode=bandwidth, scale=bandwidth_scale)
        posteriors, affinities, sigma2 = model.posteriors(common, costs, sigma2=sigma2)
        posterior_entropy = mean_posterior_entropy(posteriors)
        transport_distances = torch.stack([
            (plan * cost).sum().detach() for plan, cost in zip(plans, costs)
        ])
        inverse_distances = (transport_distances + 1e-8).reciprocal()
        view_weights = inverse_distances / inverse_distances.sum().clamp_min(1e-12)

        unaligned_indices = torch.nonzero(~aligned, as_tuple=False).flatten()
        pool_size = int(unaligned_indices.numel())
        offset_lookup = np.full(n_total, -1, dtype=np.int64)
        offset_lookup[unaligned_indices.detach().cpu().numpy()] = np.arange(pool_size, dtype=np.int64)

        pairs = []
        for m in range(model.num_views):
            for n in range(m + 1, model.num_views):
                pair = _pair_matching_state(
                    posteriors[m], posteriors[n], affinities[m], affinities[n], unaligned_indices,
                    model.num_clusters, graph_neighbors, matching_epsilon, sinkhorn_iterations,
                )
                pairs.append({"views": (m, n), **pair})

    # Eq. (36) sums over every view pair; the top-level matching keys mirror
    # pair (0, 1) so two-view callers keep working.
    first = pairs[0]
    return {
        "sigma2": sigma2.detach(),
        "view_weights": view_weights.detach(),
        "unaligned_lookup": offset_lookup,
        "unaligned_indices": unaligned_indices.detach(),
        "pairs": pairs,
        **{key: value for key, value in first.items() if key != "views"},
        **{key: float(np.mean([pair[key] for pair in pairs])) for key in MATCHING_INFO_KEYS},
        "transport_distances": transport_distances.detach(),
        "posterior_entropy": posterior_entropy,
    }


MATCHING_INFO_KEYS = (
    "matching_edges",
    "matching_row_marginal_error",
    "matching_col_marginal_error",
    "matching_direct_edge_fraction",
    "matching_same_component_fraction",
)


def _pair_matching_state(
    posterior_m, posterior_n, affinity_m, affinity_n, unaligned_indices,
    num_clusters, graph_neighbors, matching_epsilon, sinkhorn_iterations,
):
    """Sparse full-pool matching between two views over the unaligned rows."""
    pool_size = int(unaligned_indices.numel())
    device = posterior_m.device
    if pool_size >= 2:
        q_left = posterior_m.index_select(0, unaligned_indices).detach()
        q_right = posterior_n.index_select(0, unaligned_indices).detach()
        g_left = affinity_m.index_select(0, unaligned_indices).detach()
        g_right = affinity_n.index_select(0, unaligned_indices).detach()
        rows, cols, row_weights, col_weights, matching_info = global_sparse_matching(
            q_left,
            q_right,
            g_left,
            g_right,
            graph_neighbors=graph_neighbors,
            matching_epsilon=matching_epsilon,
            sinkhorn_iterations=sinkhorn_iterations,
        )
        rows_cpu = rows.detach().cpu().numpy()
        cols_cpu = cols.detach().cpu().numpy()
        row_counts = np.bincount(rows_cpu, minlength=pool_size)
        col_counts = np.bincount(cols_cpu, minlength=pool_size)
        row_ptr = np.concatenate(([0], np.cumsum(row_counts))).astype(np.int64)
        col_order = torch.argsort(cols, stable=True).detach().cpu().numpy().astype(np.int64, copy=False)
        col_ptr = np.concatenate(([0], np.cumsum(col_counts))).astype(np.int64)
    else:
        q_left = posterior_m.new_empty((0, num_clusters))
        q_right = posterior_n.new_empty((0, num_clusters))
        rows = torch.empty(0, dtype=torch.long, device=device)
        cols = torch.empty(0, dtype=torch.long, device=device)
        row_weights = torch.empty(0, dtype=posterior_m.dtype, device=device)
        col_weights = torch.empty(0, dtype=posterior_m.dtype, device=device)
        row_ptr = np.zeros(pool_size + 1, dtype=np.int64)
        col_order = np.empty(0, dtype=np.int64)
        col_ptr = np.zeros(pool_size + 1, dtype=np.int64)
        matching_info = {key: 0.0 for key in MATCHING_INFO_KEYS}
    return {
        "global_posteriors": [q_left, q_right],
        "rows": rows,
        "cols": cols,
        "row_weights": row_weights.detach(),
        "col_weights": col_weights.detach(),
        "row_ptr": row_ptr,
        "col_order": col_order,
        "col_ptr": col_ptr,
        **matching_info,
    }


def train_joint_epoch(
    model,
    loader,
    optimizer,
    device,
    epsilon=0.1,
    graph_weight=0.05,
    graph_neighbors=10,
    momentum=0.98,
    sinkhorn_iterations=200,
    matching_epsilon=0.1,
    max_batches=0,
    center_learning_rate=None,
    global_matching_state=None,
    paired_prior=False,
    unaligned_matching=True,
    paired_weight=1.0,
    rec_weight=1.0,
):
    model.train()
    totals = {}
    batches = 0
    if center_learning_rate is None:
        center_learning_rate = optimizer.param_groups[0]["lr"]

    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        views, aligned_mask, sample_indices = _batch_views(batch, device)
        if global_matching_state is None:
            outputs = model(views)
        else:
            outputs = model(views, posterior_sigma2=global_matching_state["sigma2"])
        source_mass = torch.full(
            (views[0].shape[0],), 1.0 / views[0].shape[0], dtype=views[0].dtype, device=device
        )
        plans = [
            sinkhorn(cost, source_mass, model.masses, epsilon=epsilon, iterations=sinkhorn_iterations)
            for cost in outputs["costs"]
        ]
        loss, metrics, _, _ = total_loss(
            views,
            outputs,
            plans,
            graph_weight=graph_weight,
            graph_neighbors=graph_neighbors,
            aligned_mask=aligned_mask,
            matching_epsilon=matching_epsilon,
            sinkhorn_iterations=sinkhorn_iterations,
            global_matching_state=global_matching_state,
            sample_indices=sample_indices,
            paired_prior=paired_prior,
            unaligned_matching=unaligned_matching,
            paired_weight=paired_weight,
            rec_weight=rec_weight,
        )
        center_gradient = transport_center_gradient(model.centers, outputs["costs"], plans)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        model.centers.grad = None
        optimizer.step()
        with torch.no_grad():
            model.centers.add_(center_gradient, alpha=-center_learning_rate)
            model.project_centers_()
        previous_masses = model.masses.clone()
        model.update_masses_from_plans_(plans, momentum=momentum)

        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value.detach().item()
        totals["mass_update_delta"] = totals.get("mass_update_delta", 0.0) + torch.max(
            torch.abs(model.masses - previous_masses)
        ).detach().item()
        totals["center_gradient_norm"] = totals.get("center_gradient_norm", 0.0) + center_gradient.norm().item()
        totals["center_step_norm"] = totals.get("center_step_norm", 0.0) + (center_learning_rate * center_gradient.norm()).item()
        batches += 1

    return {key: value / max(batches, 1) for key, value in totals.items()}
