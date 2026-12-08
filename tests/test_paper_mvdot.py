import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from datasets.paper_alignment import PaperAlignedRateDataset
from evaluation.paper_evaluation import evaluate_paper_model, _global_sparse_matching
from losses.paper_objectives import graph_laplacian_loss, paired_prior_matching_loss, total_loss
from models.paper_mvdot import PaperMvDOT, mean_posterior_entropy, posterior_bandwidth
from ot.paper_sinkhorn import sinkhorn, sparse_sinkhorn
from training.paper_training import build_global_matching_state, build_joint_optimizer, initialize_paired_centers, refine_matchings, train_joint_epoch, transport_center_gradient


class PaperMvDOTTests(unittest.TestCase):
    def test_sinkhorn_respects_marginals(self):
        torch.manual_seed(1)
        cost = torch.rand(7, 3, dtype=torch.float64)
        source = torch.full((7,), 1.0 / 7, dtype=torch.float64)
        target = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        plan = sinkhorn(cost, source, target, epsilon=0.2, iterations=200, tolerance=None)
        self.assertTrue(torch.allclose(plan.sum(dim=1), source, atol=1e-5))
        self.assertTrue(torch.allclose(plan.sum(dim=0), target, atol=1e-5))

    def test_sparse_sinkhorn_respects_marginals(self):
        torch.manual_seed(5)
        n = 8
        rows = []
        cols = []
        for i in range(n):
            rows.extend([i, (i + 1) % n, (i + 2) % n])
            cols.extend([i, (i + 1) % n, (i + 2) % n])
        rows = torch.tensor(rows, dtype=torch.long)
        cols = torch.tensor(cols, dtype=torch.long)
        costs = torch.rand(rows.numel())
        mass = torch.full((n,), 1.0 / n)
        plan = sparse_sinkhorn(costs, rows, cols, n, n, mass, mass, epsilon=0.2, iterations=200)
        row_mass = torch.zeros(n).scatter_add_(0, rows, plan)
        col_mass = torch.zeros(n).scatter_add_(0, cols, plan)
        self.assertTrue(torch.allclose(row_mass, mass, atol=1e-4))
        self.assertTrue(torch.allclose(col_mass, mass, atol=1e-4))

    def test_alignment_permutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.pt"
            view1 = torch.rand(20, 16)
            view2 = torch.rand(20, 16)
            labels = torch.arange(20) % 4
            torch.save({"view1": view1, "view2": view2, "labels": labels}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.5, seed=7)
            self.assertEqual(dataset.aligned_count, 10)
            self.assertEqual(sorted(dataset.view2_indices.tolist()), list(range(20)))
            self.assertTrue(torch.equal(dataset.view2_indices[:10], torch.arange(10)))
            self.assertTrue(torch.all(dataset.view2_indices[10:] != torch.arange(10, 20)))

    def test_laplacian_loss_has_gradient(self):
        z = torch.randn(12, 5, requires_grad=True)
        loss = graph_laplacian_loss(z, neighbors=3)
        self.assertGreaterEqual(loss.detach().item(), -1e-6)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_joint_objectives_backpropagate(self):
        torch.manual_seed(2)
        model = PaperMvDOT([16, 16], num_clusters=4, latent_dim=5, hidden_dims=(12, 10, 8))
        views = [torch.rand(10, 16), torch.rand(10, 16)]
        aligned_mask = torch.tensor([True] * 4 + [False] * 6)
        latents = [autoencoder.encode(view) for autoencoder, view in zip(model.autoencoders, views)]
        model.initialize_spherical_kmeans(latents, seed=9, iterations=5)
        output = model(views)
        source = torch.full((10,), 0.1)
        plans = [sinkhorn(cost, source, model.masses, epsilon=0.2, iterations=30) for cost in output["costs"]]
        loss, metrics, matching, matching_costs = total_loss(
            views,
            output,
            plans,
            graph_weight=0.05,
            graph_neighbors=3,
            aligned_mask=aligned_mask,
            matching_epsilon=0.2,
            sinkhorn_iterations=30,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(matching), 1)
        self.assertEqual(len(matching_costs), 1)
        loss.backward()
        self.assertIsNotNone(model.centers.grad)
        self.assertTrue(torch.isfinite(model.centers.grad).all())
        self.assertTrue(torch.allclose(model.centers.norm(dim=1), torch.ones(4), atol=1e-4))

    def test_sample_matching_loss_uses_only_unaligned_samples(self):
        torch.manual_seed(3)
        model = PaperMvDOT([16, 16], num_clusters=4, latent_dim=5, hidden_dims=(12, 10, 8))
        views = [torch.rand(8, 16), torch.rand(8, 16)]
        outputs = model(views)
        source = torch.full((8,), 1.0 / 8)
        plans = [sinkhorn(cost, source, model.masses, epsilon=0.2, iterations=25) for cost in outputs["costs"]]
        aligned = torch.ones(8, dtype=torch.bool)
        _, metrics, matrices, pair_costs = total_loss(
            views, outputs, plans, graph_weight=0.05, graph_neighbors=3,
            aligned_mask=aligned, matching_epsilon=0.2, sinkhorn_iterations=25,
        )
        self.assertEqual(metrics["sample_matching_loss"].detach().item(), 0.0)
        self.assertEqual(matrices, [])
        self.assertEqual(pair_costs, [])

    def test_global_matching_does_not_force_same_index_edges(self):
        n = 6
        left = torch.eye(n, dtype=torch.float32)
        permutation = torch.tensor([1, 2, 3, 4, 5, 0])
        right = left[permutation]
        rows, cols, row_weights, _, info = _global_sparse_matching(
            left, right, left, right, graph_neighbors=1,
            matching_epsilon=0.2, sinkhorn_iterations=500,
        )
        expected = torch.argsort(permutation)
        expected_weight = row_weights[(cols.cpu() == expected[rows.cpu()])].sum()
        diagonal_weight = row_weights[rows == cols].sum()
        self.assertGreater(expected_weight.item(), diagonal_weight.item())
        self.assertGreater(info["matching_edges"], 0)
        self.assertLess(info["matching_row_marginal_error"], 1e-4)
        self.assertLess(info["matching_col_marginal_error"], 1e-4)

    def test_global_evaluation_uses_sparse_matching_across_unaligned_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.pt"
            torch.manual_seed(11)
            torch.save({
                "view1": torch.rand(32, 12),
                "view2": torch.rand(32, 12),
                "labels": torch.arange(32) % 4,
            }, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.25, seed=13)
            model = PaperMvDOT([12, 12], num_clusters=4, latent_dim=5, hidden_dims=(10, 8, 6))
            result = evaluate_paper_model(
                model, dataset, batch_size=7, device=torch.device("cpu"),
                graph_neighbors=3,
                matching_epsilon=0.2, sinkhorn_iterations=200,
            )
            self.assertEqual(result["samples"], 32)
            self.assertGreater(result["matching_edges"], 0)
            self.assertLess(result["matching_row_marginal_error"], 1e-4)
            self.assertLess(result["matching_col_marginal_error"], 1e-4)
            self.assertTrue(np.isfinite(result["acc"]))
            reference = result["reference_view"]
            for ref in (0, 1):
                for key in ("acc", "nmi", "ari"):
                    self.assertTrue(np.isfinite(result[f"{key}_ref{ref}"]))
            self.assertEqual(result["acc"], result[f"acc_ref{reference}"])
            self.assertLessEqual(result["posterior_entropy"], np.log(4) + 1e-6)

    def test_plan_bandwidth_is_tighter_than_mean_bandwidth(self):
        # Two well-separated blobs: the plan-weighted cost of the mass actually
        # sent to each center is far smaller than the all-sample mean cost.
        torch.manual_seed(3)
        centers = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        h = torch.cat([centers[0] + 0.05 * torch.randn(20, 2), centers[1] + 0.05 * torch.randn(20, 2)])
        cost = torch.cdist(h, centers).square()
        mass = torch.full((40,), 1.0 / 40)
        plan = sinkhorn(cost, mass, torch.tensor([0.5, 0.5]), epsilon=0.05, iterations=200)
        sigma_mean = posterior_bandwidth([cost], mode="mean")
        sigma_plan = posterior_bandwidth([cost], [plan], mode="plan")
        self.assertTrue(torch.all(sigma_plan < sigma_mean))

        def posterior(sigma2):
            affinity = torch.exp(-cost / (2.0 * sigma2.unsqueeze(0)))
            return affinity / affinity.sum(dim=1, keepdim=True)

        self.assertLess(mean_posterior_entropy([posterior(sigma_plan)]), mean_posterior_entropy([posterior(sigma_mean)]))
        with self.assertRaises(ValueError):
            posterior_bandwidth([cost], mode="plan")

    def test_identity_mapping_init_keeps_latent_centers_valid_for_common_space(self):
        model = PaperMvDOT(input_dims=[6, 4], num_clusters=3, latent_dim=5, hidden_dims=(8, 8, 8), mapping_init="identity")
        views = [torch.randn(7, 6), torch.randn(7, 4)]
        latents, _, common = model.encode_views(views)
        for latent, h in zip(latents, common):
            self.assertTrue(torch.allclose(latent, h))
        with self.assertRaises(ValueError):
            PaperMvDOT(input_dims=[6, 4], mapping_init="orthogonal")

    def test_paired_prior_loss_rewards_agreeing_aligned_pairs(self):
        weights = torch.tensor([0.5, 0.5])
        aligned = torch.tensor([True, True, False])
        agree = torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]])
        disagree = torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.5, 0.5]])
        low = paired_prior_matching_loss([agree, agree], aligned, weights)
        high = paired_prior_matching_loss([agree, disagree], aligned, weights)
        self.assertLess(low.item(), high.item())
        none = paired_prior_matching_loss([agree, disagree], torch.zeros(3, dtype=torch.bool), weights)
        self.assertEqual(none.item(), 0.0)

    def test_paired_center_init_gives_each_center_one_class_in_both_views(self):
        # Two views in orthogonal subspaces with their own cluster directions;
        # view 1's cluster order is permuted relative to view 0.
        torch.manual_seed(5)
        k, per = 3, 20
        labels = torch.arange(k).repeat_interleave(per)
        view0_dirs = torch.eye(6)[:k] * 5.0
        view1_dirs = torch.eye(6)[3:3 + k][[2, 0, 1]] * 5.0
        z0 = view0_dirs[labels] + 0.05 * torch.randn(k * per, 6)
        z1 = view1_dirs[labels] + 0.05 * torch.randn(k * per, 6)
        model = PaperMvDOT([6, 6], num_clusters=k, latent_dim=6, hidden_dims=(8, 8, 8), mapping_init="identity")
        aligned = torch.zeros(k * per, dtype=torch.bool)
        aligned[::4] = True
        initialize_paired_centers(model, [z0, z1], aligned, seed=0, restarts=3)
        assign0 = torch.cdist(z0, model.centers).argmin(dim=1)
        assign1 = torch.cdist(z1, model.centers).argmin(dim=1)
        self.assertTrue(torch.equal(assign0, assign1))
        self.assertEqual(torch.unique(assign0).numel(), k)

    def test_joint_training_uses_full_unaligned_pool_matching_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            torch.manual_seed(29)
            torch.save({
                "view1": torch.rand(24, 12),
                "view2": torch.rand(24, 12),
                "labels": torch.arange(24) % 3,
            }, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.25, seed=31)
            model = PaperMvDOT([12, 12], num_clusters=3, latent_dim=5, hidden_dims=(10, 8, 6))
            state = build_global_matching_state(
                model, dataset, batch_size=8, device=torch.device("cpu"),
                epsilon=0.2, graph_neighbors=3, matching_epsilon=0.2,
                sinkhorn_iterations=250,
            )
            self.assertEqual(state["global_posteriors"][0].shape[0], 18)
            self.assertGreater(state["matching_edges"], 0)
            self.assertLess(state["matching_row_marginal_error"], 1e-4)
            self.assertLess(state["matching_col_marginal_error"], 1e-4)
            loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
            optimizer = build_joint_optimizer(model, learning_rate=1e-3)
            metrics = train_joint_epoch(
                model, loader, optimizer, torch.device("cpu"), epsilon=0.2,
                graph_weight=0.05, graph_neighbors=3, sinkhorn_iterations=40,
                global_matching_state=state, max_batches=2,
            )
            self.assertTrue(np.isfinite(metrics["sample_matching_loss"]))
            self.assertTrue(np.isfinite(metrics["total_loss"]))
            self.assertGreater(metrics["sample_matching_loss"], 0.0)
            self.assertTrue(torch.allclose(model.centers.norm(dim=1), torch.ones(3), atol=1e-4))

    def test_multi_view_dataset_unaligns_each_view_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "views.pt"
            views = [torch.rand(20, d) for d in (6, 7, 8)]
            torch.save({"views": views, "labels": torch.arange(20) % 4}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.5, seed=3)
            self.assertEqual(dataset.num_views, 3)
            self.assertTrue(torch.equal(dataset.view_indices[0], torch.arange(20)))
            for indices in dataset.view_indices[1:]:
                self.assertEqual(sorted(indices.tolist()), list(range(20)))
                self.assertTrue(torch.equal(indices[:10], torch.arange(10)))
                self.assertTrue(torch.all(indices[10:] != torch.arange(10, 20)))
            self.assertFalse(torch.equal(dataset.view_indices[1], dataset.view_indices[2]))
            item_views, item_labels, aligned, index = dataset[15]
            self.assertEqual([v.shape[0] for v in item_views], [6, 7, 8])
            self.assertTrue(torch.equal(item_views[2], views[2][dataset.view_indices[2][15]]))
            self.assertEqual(int(item_labels[1]), int(dataset.labels[dataset.view_indices[1][15]]))
            self.assertFalse(aligned)

    def test_oracle_matching_links_each_unaligned_row_to_its_true_partner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three.pt"
            torch.save({"views": [torch.rand(24, d) for d in (10, 12, 9)], "labels": torch.arange(24) % 3}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.25, seed=5)
            model = PaperMvDOT([10, 12, 9], num_clusters=3, latent_dim=5, hidden_dims=(10, 8, 6), mapping_init="identity")
            state = build_global_matching_state(
                model, dataset, batch_size=8, device=torch.device("cpu"), epsilon=0.2, oracle_matching=True,
            )
            unaligned = state["unaligned_indices"].numpy()
            self.assertEqual(len(state["pairs"]), 3)
            for pair in state["pairs"]:
                m, n = pair["views"]
                rows, cols = pair["rows"].numpy(), pair["cols"].numpy()
                self.assertEqual(sorted(cols.tolist()), list(range(unaligned.size)))
                np.testing.assert_array_equal(
                    dataset.view_indices[m].numpy()[unaligned[rows]],
                    dataset.view_indices[n].numpy()[unaligned[cols]],
                )
                self.assertTrue(np.array_equal(cols[pair["col_order"]], np.arange(unaligned.size)))

    def test_three_view_training_and_evaluation_cover_every_view_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three.pt"
            torch.manual_seed(11)
            torch.save({"views": [torch.rand(24, d) for d in (10, 12, 9)], "labels": torch.arange(24) % 3}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.25, seed=5)
            model = PaperMvDOT([10, 12, 9], num_clusters=3, latent_dim=5, hidden_dims=(10, 8, 6), mapping_init="identity")
            state = build_global_matching_state(
                model, dataset, batch_size=8, device=torch.device("cpu"),
                epsilon=0.2, graph_neighbors=3, matching_epsilon=0.2, sinkhorn_iterations=250,
            )
            self.assertEqual([pair["views"] for pair in state["pairs"]], [(0, 1), (0, 2), (1, 2)])
            self.assertTrue(all(pair["rows"].numel() > 0 for pair in state["pairs"]))
            loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
            metrics = train_joint_epoch(
                model, loader, build_joint_optimizer(model, learning_rate=1e-3), torch.device("cpu"),
                epsilon=0.2, graph_neighbors=3, sinkhorn_iterations=40, global_matching_state=state,
                max_batches=2, paired_prior=True,
            )
            self.assertTrue(np.isfinite(metrics["total_loss"]))
            self.assertGreater(metrics["sample_matching_loss"], 0.0)
            result = evaluate_paper_model(
                model, dataset, batch_size=8, device=torch.device("cpu"), epsilon=0.2,
                graph_neighbors=3, matching_epsilon=0.2, sinkhorn_iterations=100,
            )
            for key in ("acc_ref0", "acc_ref1", "acc_ref2", "acc_view2_only",
                        "matching_same_label_mass", "true_pair_cluster_agreement"):
                self.assertIn(key, result)
            self.assertEqual(result["samples"], 24)

    def test_paired_center_init_aligns_clusters_across_three_views(self):
        torch.manual_seed(8)
        k, per, dim = 3, 20, 9
        labels = torch.arange(k).repeat_interleave(per)
        orders = ([0, 1, 2], [1, 2, 0], [2, 0, 1])
        latents = [
            (torch.eye(dim)[3 * v:3 * v + k][order] * 5.0)[labels] + 0.05 * torch.randn(k * per, dim)
            for v, order in enumerate(orders)
        ]
        model = PaperMvDOT([dim] * 3, num_clusters=k, latent_dim=dim, hidden_dims=(8, 8, 8), mapping_init="identity")
        aligned = torch.zeros(k * per, dtype=torch.bool)
        aligned[::3] = True
        initialize_paired_centers(model, latents, aligned, seed=0, restarts=3)
        assignments = [torch.cdist(z, model.centers).argmin(dim=1) for z in latents]
        self.assertTrue(torch.equal(assignments[0], assignments[1]))
        self.assertTrue(torch.equal(assignments[0], assignments[2]))
        self.assertEqual(torch.unique(assignments[0]).numel(), k)

    def test_unpaired_silhouette_init_uses_the_best_separated_view(self):
        torch.manual_seed(4)
        k, per = 3, 20
        labels = torch.arange(k).repeat_interleave(per)
        noisy = torch.randn(k * per, 6) + torch.tensor([0.0, 0.0, 0.0, 4.0, 4.0, 4.0])
        clean = (torch.eye(6)[:k] * 5.0)[labels] + 0.05 * torch.randn(k * per, 6)
        model = PaperMvDOT([6, 6], num_clusters=k, latent_dim=6, hidden_dims=(8, 8, 8), mapping_init="identity")
        no_pairs = torch.zeros(k * per, dtype=torch.bool)
        initialize_paired_centers(model, [noisy, clean], no_pairs, seed=0, restarts=3, unpaired_init="silhouette")
        assignment = torch.cdist(clean, model.centers).argmin(dim=1)
        self.assertEqual(torch.unique(assignment).numel(), k)
        for cluster in range(k):
            self.assertEqual(torch.unique(assignment[labels == cluster]).numel(), 1)

    def test_joint_optimizer_excludes_barycenter_centers(self):
        model = PaperMvDOT([8, 8], num_clusters=3, latent_dim=4, hidden_dims=(6, 6, 8))
        optimizer = build_joint_optimizer(model, learning_rate=1e-3)
        optimizer_parameter_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertNotIn(id(model.centers), optimizer_parameter_ids)
        self.assertIn(id(model.mapping.weight), optimizer_parameter_ids)
        self.assertTrue(all(id(parameter) not in optimizer_parameter_ids for parameter in [model.centers]))

    def test_center_gradient_matches_fixed_plan_transport_gradient(self):
        centers = torch.nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        h1 = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
        h2 = torch.tensor([[0.5, 0.5], [0.9, 0.1]])
        plan1 = torch.tensor([[0.4, 0.1], [0.1, 0.4]])
        plan2 = torch.tensor([[0.2, 0.3], [0.3, 0.2]])
        costs = [
            (h.unsqueeze(1) - centers.unsqueeze(0)).square().sum(dim=2)
            for h in (h1, h2)
        ]
        plans = [plan1, plan2]
        gradient = transport_center_gradient(centers, costs, plans)
        expected = torch.zeros_like(centers)
        for h, plan in zip((h1, h2), plans):
            for i in range(h.shape[0]):
                for k in range(centers.shape[0]):
                    expected[k] += 2.0 * plan[i, k] * (centers.detach()[k] - h[i])
        self.assertTrue(torch.allclose(gradient, expected, atol=1e-6))

    def test_mass_update_is_fixed_under_exact_marginals(self):
        model = PaperMvDOT([8, 8], num_clusters=3, latent_dim=4, hidden_dims=(6, 6, 8))
        source = torch.full((5,), 0.2)
        costs = [torch.rand(5, 3), torch.rand(5, 3)]
        plans = [sinkhorn(cost, source, model.masses, epsilon=0.2, iterations=200, tolerance=None) for cost in costs]
        before = model.masses.clone()
        empirical = model.update_masses_from_plans_(plans, momentum=0.95)
        self.assertTrue(torch.allclose(empirical, before, atol=1e-5))
        self.assertTrue(torch.allclose(model.masses, before, atol=1e-5))


    @staticmethod
    def _dense_pair(views, matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        rows, cols = np.nonzero(matrix)
        values = matrix[rows, cols]
        return {
            "views": views,
            "rows": torch.as_tensor(rows),
            "cols": torch.as_tensor(cols),
            "row_weights": torch.as_tensor(values / matrix.sum(axis=1)[rows]),
            "col_weights": torch.as_tensor(values / matrix.sum(axis=0)[cols]),
        }

    def _three_view_pairs(self):
        diagonal = np.full((4, 4), 0.1) + np.eye(4) * 0.6
        wrong = diagonal.copy()
        wrong[0] = [0.35, 0.45, 0.1, 0.1]
        wrong[1] = [0.45, 0.35, 0.1, 0.1]
        return [self._dense_pair((0, 1), wrong), self._dense_pair((0, 2), diagonal), self._dense_pair((1, 2), diagonal)]

    def test_cycle_consistency_corrects_a_match_the_other_views_contradict(self):
        pairs = self._three_view_pairs()
        before = pairs[0]["row_weights"].numpy().copy()
        self.assertEqual(int(np.argmax(before[:4])), 1)  # row 0 prefers the wrong partner
        refine_matchings(pairs, 4, cycle_consistency=True)
        after = pairs[0]["row_weights"].numpy()
        rows = pairs[0]["rows"].numpy()
        self.assertEqual(int(np.argmax(after[rows == 0])), 0)
        for pair in pairs:
            row_sum = np.bincount(pair["rows"].numpy(), weights=pair["row_weights"].numpy(), minlength=4)
            np.testing.assert_allclose(row_sum, 1.0, atol=1e-9)

    def test_mutual_filter_keeps_at_most_one_unit_edge_per_row_and_column(self):
        pairs = self._three_view_pairs()
        refine_matchings(pairs, 4, match_filter="mutual")
        for pair in pairs:
            rows, cols = pair["rows"].numpy(), pair["cols"].numpy()
            kept = pair["row_weights"].numpy() > 0
            self.assertTrue(np.all(np.bincount(rows[kept], minlength=4) <= 1))
            self.assertTrue(np.all(np.bincount(cols[kept], minlength=4) <= 1))
            np.testing.assert_allclose(pair["row_weights"].numpy()[kept], 1.0)
            np.testing.assert_allclose(pair["col_weights"].numpy()[kept], 1.0)
        # Rows 0 and 1 of pair (0, 1) both prefer column 0 or 1 ambiguously; the
        # unambiguous rows 2 and 3 keep their diagonal match.
        rows, cols = pairs[0]["rows"].numpy(), pairs[0]["cols"].numpy()
        kept = pairs[0]["row_weights"].numpy() > 0
        self.assertIn((2, 2), set(zip(rows[kept].tolist(), cols[kept].tolist())))

    def test_refined_matching_trains_and_reports_its_purity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three.pt"
            torch.manual_seed(3)
            torch.save({"views": [torch.rand(24, d) for d in (10, 12, 9)], "labels": torch.arange(24) % 3}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.25, seed=5)
            model = PaperMvDOT([10, 12, 9], num_clusters=3, latent_dim=5, hidden_dims=(10, 8, 6), mapping_init="identity")
            state = build_global_matching_state(
                model, dataset, batch_size=8, device=torch.device("cpu"), epsilon=0.2, graph_neighbors=3,
                matching_epsilon=0.2, sinkhorn_iterations=250, cycle_consistency=True, match_filter="mutual",
            )
            self.assertTrue(0.0 < state["train_matching_coverage"] <= 1.0)
            self.assertTrue(0.0 <= state["train_matching_purity"] <= 1.0)
            loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
            metrics = train_joint_epoch(
                model, loader, build_joint_optimizer(model, 1e-3), torch.device("cpu"), epsilon=0.2,
                graph_neighbors=3, sinkhorn_iterations=100, global_matching_state=state, paired_prior=True,
            )
            self.assertTrue(np.isfinite(metrics["total_loss"]))


    def test_anchor_init_picks_the_view_with_stable_clusters(self):
        torch.manual_seed(0)
        k, per = 3, 40
        labels = torch.arange(k).repeat_interleave(per)
        directions = torch.eye(6)[:k] * 5.0
        clustered = directions[labels] + 0.3 * torch.randn(k * per, 6)
        noise = torch.randn(k * per, 6)
        model = PaperMvDOT([6, 6], num_clusters=k, latent_dim=6, hidden_dims=(6, 6, 6))
        initialize_paired_centers(model, [noise, clustered], torch.zeros(k * per, dtype=torch.bool),
                                  seed=1, unpaired_init="anchor")
        self.assertEqual(model.anchor_view, 1)

    def test_anchor_prediction_scores_unaligned_rows_from_the_anchor_view_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three.pt"
            torch.manual_seed(4)
            torch.save({"views": [torch.rand(24, d) for d in (10, 12, 9)], "labels": torch.arange(24) % 3}, path)
            dataset = PaperAlignedRateDataset(path, aligned_rate=0.0, seed=5)
            model = PaperMvDOT([10, 12, 9], num_clusters=3, latent_dim=5, hidden_dims=(10, 8, 6), mapping_init="identity")
            result = evaluate_paper_model(
                model, dataset, batch_size=8, device=torch.device("cpu"), epsilon=0.2, graph_neighbors=3,
                matching_epsilon=0.2, sinkhorn_iterations=100, reference_view=2, unaligned_prediction="anchor",
            )
            self.assertEqual(result["reference_view"], 2)
            self.assertAlmostEqual(result["acc"], result["acc_view2_only"], places=9)


if __name__ == "__main__":
    unittest.main()
