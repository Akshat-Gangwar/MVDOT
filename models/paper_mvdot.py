import torch
from torch import nn
from torch.nn import functional as F


def normalize_rows(x, eps=1e-12):
    return F.normalize(x, p=2, dim=1, eps=eps)


POSTERIOR_BANDWIDTHS = ("mean", "plan")


def posterior_bandwidth(costs, plans=None, mode="mean", scale=1.0):
    """Per-center Gaussian bandwidth sigma^2 for the anchor graph (Sec. 4.3.1).

    The paper does not specify sigma. "mean" uses each center's mean cost over
    all samples (the original choice). "plan" uses the transport-weighted mean
    cost of the mass actually assigned to each center, a much tighter scale.
    ``scale`` multiplies the result; values below 1 sharpen the posteriors.
    """
    if mode == "mean":
        sigma2 = torch.cat(costs, dim=0).detach().mean(dim=0)
    elif mode == "plan":
        if plans is None:
            raise ValueError("plan bandwidth requires transport plans")
        weighted = sum((plan.detach() * cost.detach()).sum(dim=0) for plan, cost in zip(plans, costs))
        mass = sum(plan.detach().sum(dim=0) for plan in plans)
        sigma2 = weighted / mass.clamp_min(1e-12)
    else:
        raise ValueError(f"unknown posterior bandwidth mode: {mode}")
    return (sigma2 * scale).clamp_min(1e-4)


def mean_posterior_entropy(posteriors):
    """Mean Shannon entropy (nats) over all views and samples; ln(K) is uniform."""
    entropies = [-(q * q.clamp_min(1e-12).log()).sum(dim=1) for q in posteriors]
    return torch.cat(entropies).mean().item()


class ViewAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=128, hidden_dims=(500, 500, 2000)):
        super().__init__()
        dims = [input_dim, *hidden_dims, latent_dim]
        encoder = []
        for i in range(len(dims) - 1):
            encoder.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                encoder.append(nn.ReLU(inplace=True))
        self.encoder = nn.Sequential(*encoder)

        decoder_dims = [latent_dim, *reversed(hidden_dims), input_dim]
        decoder = []
        for i in range(len(decoder_dims) - 1):
            decoder.append(nn.Linear(decoder_dims[i], decoder_dims[i + 1]))
            if i < len(decoder_dims) - 2:
                decoder.append(nn.ReLU(inplace=True))
            elif input_dim == 784:
                decoder.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class PaperMvDOT(nn.Module):
    def __init__(
        self,
        input_dims,
        num_clusters=10,
        latent_dim=128,
        hidden_dims=(500, 500, 2000),
        mapping_init="default",
        view_norm=False,
        sphere_common=False,
    ):
        super().__init__()
        if len(input_dims) < 2:
            raise ValueError("MvDOT requires at least two views")
        self.input_dims = list(input_dims)
        self.num_views = len(input_dims)
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.autoencoders = nn.ModuleList([
            ViewAutoencoder(dim, latent_dim=latent_dim, hidden_dims=hidden_dims)
            for dim in input_dims
        ])
        self.mapping = nn.Linear(latent_dim, latent_dim)
        if mapping_init == "identity":
            # Eq. (28) fits centers on Z while costs use H = F_m(Z); starting F_m
            # at the identity keeps those centers valid for H when joint training begins.
            with torch.no_grad():
                self.mapping.weight.copy_(torch.eye(latent_dim))
                self.mapping.bias.zero_()
        elif mapping_init != "default":
            raise ValueError(f"unknown mapping_init: {mapping_init}")
        # Deviation options (not in the paper): warm-up latents of different views
        # occupy disjoint cones with norms far from the unit-norm centers.
        # view_norm standardizes each view's Z (no learnable affine) before F_m so
        # the views share one region; sphere_common puts H on the centers' sphere.
        self.view_norms = nn.ModuleList([
            nn.BatchNorm1d(latent_dim, affine=False) if view_norm else nn.Identity()
            for _ in input_dims
        ])
        self.sphere_common = sphere_common
        self.centers = nn.Parameter(normalize_rows(torch.randn(num_clusters, latent_dim)))
        self.register_buffer("masses", torch.full((num_clusters,), 1.0 / num_clusters))

    def encode_views(self, views):
        if len(views) != self.num_views:
            raise ValueError(f"expected {self.num_views} views, got {len(views)}")
        latents = []
        reconstructions = []
        common = []
        for view, autoencoder, view_norm in zip(views, self.autoencoders, self.view_norms):
            z, reconstruction = autoencoder(view)
            h = self.mapping(view_norm(z))
            if self.sphere_common:
                h = normalize_rows(h)
            latents.append(z)
            reconstructions.append(reconstruction)
            common.append(h)
        return latents, reconstructions, common

    def transport_costs(self, common):
        return [torch.cdist(h, self.centers, p=2).square() for h in common]

    def posteriors(self, common, costs=None, sigma2=None):
        if costs is None:
            costs = self.transport_costs(common)
        if sigma2 is None:
            sigma2 = posterior_bandwidth(costs, mode="mean")
        else:
            sigma2 = sigma2.to(device=common[0].device, dtype=common[0].dtype).clamp_min(1e-4)
        affinities = [torch.exp(-cost / (2.0 * sigma2.unsqueeze(0))) for cost in costs]
        posteriors = [affinity / affinity.sum(dim=1, keepdim=True).clamp_min(1e-12) for affinity in affinities]
        return posteriors, affinities, sigma2

    @torch.no_grad()
    def project_centers_(self):
        self.centers.copy_(normalize_rows(self.centers))

    @torch.no_grad()
    def update_masses_from_plans_(self, plans, momentum=0.98):
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        empirical = torch.stack([plan.sum(dim=0) for plan in plans], dim=0).mean(dim=0)
        empirical = empirical / empirical.sum().clamp_min(1e-12)
        updated = momentum * self.masses + (1.0 - momentum) * empirical
        self.masses.copy_(updated / updated.sum().clamp_min(1e-12))
        return empirical

    @torch.no_grad()
    def initialize_spherical_kmeans(self, latent_views, seed=42, iterations=50, restarts=1):
        """Spherical k-means (Eq. 28). restarts > 1 uses k-means++ seeding and
        keeps the run with the highest mean cosine to the assigned center."""
        samples = normalize_rows(torch.cat(latent_views, dim=0).detach())
        if samples.shape[0] < self.num_clusters:
            raise ValueError("number of samples must be at least the number of clusters")
        generator = torch.Generator(device=samples.device)
        generator.manual_seed(seed)
        best_score, best_centers = None, None
        for _ in range(restarts):
            if restarts == 1:
                chosen = torch.randperm(samples.shape[0], generator=generator, device=samples.device)[:self.num_clusters]
                centers = samples[chosen].clone()
            else:
                centers = self._kmeans_plus_plus(samples, generator)
            centers = self._spherical_kmeans_iterations(samples, centers, iterations)
            score = (samples @ centers.T).max(dim=1).values.mean().item()
            if best_score is None or score > best_score:
                best_score, best_centers = score, centers

        self.centers.copy_(normalize_rows(best_centers))
        self.masses.fill_(1.0 / self.num_clusters)
        # Mean cosine similarity to the assigned center (higher = tighter clusters).
        return best_score

    def _kmeans_plus_plus(self, samples, generator):
        first = torch.randint(samples.shape[0], (1,), generator=generator, device=samples.device)
        centers = [samples[first[0]]]
        for _ in range(1, self.num_clusters):
            distance = (1.0 - samples @ torch.stack(centers).T).min(dim=1).values.clamp_min(0.0)
            weights = distance.square()
            if weights.sum() <= 0:
                weights = torch.ones_like(weights)
            index = torch.multinomial(weights, 1, generator=generator)
            centers.append(samples[index[0]])
        return torch.stack(centers).clone()

    def _spherical_kmeans_iterations(self, samples, centers, iterations):
        for _ in range(iterations):
            assignments = samples @ centers.T
            labels = assignments.argmax(dim=1)
            new_centers = torch.zeros_like(centers)
            counts = torch.bincount(labels, minlength=self.num_clusters)
            new_centers.index_add_(0, labels, samples)
            nonempty = counts > 0
            new_centers[nonempty] = normalize_rows(new_centers[nonempty])
            if (~nonempty).any():
                confidence = assignments.max(dim=1).values
                replacement = torch.argsort(confidence)[:int((~nonempty).sum().item())]
                new_centers[~nonempty] = samples[replacement]
            if torch.allclose(centers, new_centers, atol=1e-5, rtol=1e-5):
                centers = new_centers
                break
            centers = new_centers
        return normalize_rows(centers)

    def forward(self, views, posterior_sigma2=None):
        latents, reconstructions, common = self.encode_views(views)
        costs = self.transport_costs(common)
        posteriors, affinities, sigma2 = self.posteriors(common, costs, sigma2=posterior_sigma2)
        return {
            "latents": latents,
            "reconstructions": reconstructions,
            "common": common,
            "costs": costs,
            "posteriors": posteriors,
            "anchor_affinities": affinities,
            "sigma2": sigma2,
            "centers": self.centers,
            "masses": self.masses,
        }
