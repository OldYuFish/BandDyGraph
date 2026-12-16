"""BandDyGraph and the four architecture controls in the ablation study."""

import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .bands import BANDS, DynamicBandGate, FixedFilterBank
    from .geometry import LAYOUTS, sensor_priors
else:
    from bands import BANDS, DynamicBandGate, FixedFilterBank
    from geometry import LAYOUTS, sensor_priors

# Paper IDs: (broadband, graph mode). Only multiband variants use a gate.
VARIANTS = {
    "E0": (False, "dynamic"),
    "E1": (True, "dynamic"),
    "E2": (False, "static"),
    "E3": (True, "static"),
    "E4": (False, "none"),
}


def logit(p):
    return math.log(p / (1.0 - p))


class TemporalConv(nn.Module):
    """Length-preserving convolution on the time axis, including even kernels."""

    def __init__(self, in_channels, out_channels, width, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, (1, width), groups=groups, bias=False)
        self.padding = ((width - 1) // 2, width // 2, 0, 0)

    def forward(self, x):
        return self.conv(F.pad(x, self.padding))


def waveform_correlation(x):
    """Signed Pearson correlations of the filtered waveforms within each window."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        centered = x.float() - x.float().mean(-1, keepdim=True)
        unit = F.normalize(centered, dim=-1, eps=1e-6)
        return (unit @ unit.transpose(-1, -2)).clamp(-1.0, 1.0)


class CompactTemporalEncoder(nn.Module):
    """Map each channel to a 32-D node using shared temporal filters and its position."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            TemporalConv(1, 8, 64), nn.BatchNorm2d(8), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
        )
        self.separable = nn.Sequential(
            TemporalConv(8, 8, 16, groups=8),
            nn.Conv2d(8, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(0.5),
        )
        self.project = nn.Linear(16 * 8 + 16 + 2, 32)
        self.position = nn.Linear(3, 32, bias=False)

    def forward(self, x, xyz):
        h = self.separable(self.local(x.unsqueeze(1)))  # [batch, 16, channels, 16]
        bins = F.adaptive_avg_pool2d(h, (h.shape[2], 8)).permute(0, 2, 1, 3).flatten(2)
        peaks = h.amax(-1).transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            stats = torch.stack((x.float().mean(-1), x.float().std(-1, correction=0)), -1)
        descriptor = torch.cat((bins, peaks, stats.to(h.dtype)), -1)
        nodes = self.project(descriptor) + 0.1 * self.position(xyz).unsqueeze(0)
        return F.elu(nodes)


class ConstrainedHierarchy(nn.Module):
    """Propagate at the electrode and region scales, then feed regions back to nodes."""

    def __init__(self, priors, graph_mode="dynamic"):
        super().__init__()
        self.graph_mode = graph_mode
        self.region_names = priors["region_names"]
        for key, value in priors.items():
            if key != "region_names":
                self.register_buffer(key, value.clone())
        self.query = nn.Linear(32, 8, bias=False)
        self.key = nn.Linear(32, 8, bias=False)
        self.distance_logit = nn.Parameter(torch.tensor(0.0))  # 2*sigmoid = 1
        self.region_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid = 0.5
        self.correlation_logit = nn.Parameter(torch.tensor(logit(0.25)))
        self.channel_message = nn.Linear(32, 32, bias=False)
        self.channel_residual_logit = nn.Parameter(torch.tensor(logit(0.2)))
        self.assignment_offset = nn.Parameter(torch.zeros_like(self.region_prior))
        self.assignment_score = nn.Linear(32, len(self.region_names), bias=False)
        nn.init.normal_(self.assignment_score.weight, std=0.001)
        self.pool_score = nn.Linear(32, 1, bias=False)
        self.region_query = nn.Linear(32, 8, bias=False)
        self.region_message = nn.Linear(32, 32, bias=False)
        self.region_residual_logit = nn.Parameter(torch.tensor(logit(0.2)))
        self.feedback = nn.Linear(32, 32, bias=False)
        self.feedback_score = nn.Linear(64, 1)
        nn.init.normal_(self.feedback_score.weight, std=0.001)
        nn.init.constant_(self.feedback_score.bias, logit(0.2))
        # Keep identical initialization/RNG and state_dict shapes across variants.
        # Inactive dynamic-only parameters receive neither gradients nor Adam decay.
        if graph_mode == "static":
            self.query.requires_grad_(False)
            self.key.requires_grad_(False)
            self.correlation_logit.requires_grad_(False)
            self.region_query.requires_grad_(False)

    @property
    def gamma(self):
        return 0.5 * self.channel_residual_logit.sigmoid()

    @property
    def region_gamma(self):
        return 0.5 * self.region_residual_logit.sigmoid()

    def channel_adjacency(self, h, correlation):
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.graph_mode == "static":
                # Per-band globally learned prior strengths, identical for every sample.
                score = (-2 * self.distance_logit.sigmoid() * self.distance_squared
                         + self.region_logit.sigmoid() * self.same_region)
                a = score.masked_fill(~self.candidate_mask, -torch.inf).softmax(-1)
                return a.unsqueeze(0).expand(h.shape[0], -1, -1)
            desc = F.normalize(h.float(), dim=-1, eps=1e-6)
            q = F.normalize(self.query(desc), dim=-1, eps=1e-6)
            k = F.normalize(self.key(desc), dim=-1, eps=1e-6)
            similarity = q @ k.transpose(-1, -2)
            similarity = 0.5 * (similarity + similarity.transpose(-1, -2))
            score = (similarity + self.correlation_logit.sigmoid() * correlation.float()
                     - 2 * self.distance_logit.sigmoid() * self.distance_squared
                     + self.region_logit.sigmoid() * self.same_region)
            return score.masked_fill(~self.candidate_mask, -torch.inf).softmax(-1)

    def assignment(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            desc = F.normalize(h.float(), dim=-1, eps=1e-6)
            correction = 2 * torch.tanh(self.assignment_offset + self.assignment_score(desc))
            logits = self.assignment_logits + correction
            logits = logits.masked_fill(~self.assignment_mask, -torch.inf)
            # The home region always retains at least 90% of each electrode's mass.
            return 0.9 * self.region_prior + 0.1 * logits.softmax(-1)

    def forward(self, h, correlation):
        a = self.channel_adjacency(h, correlation)
        h = h + self.gamma.to(h.dtype) * F.elu(self.channel_message(a.to(h.dtype) @ h))
        with torch.autocast(device_type=h.device.type, enabled=False):
            s = self.assignment(h)
            # Normalize P over electrodes for pooling and S over regions for feedback.
            scores = self.pool_score(F.normalize(h.float(), dim=-1, eps=1e-6)).tanh()
            weights = s * scores.exp()
            p = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
        r = p.transpose(-1, -2).to(h.dtype) @ h
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.graph_mode == "static":
                # Using sample-dependent p here would leave the regional graph dynamic.
                # Use fixed region memberships for the graph prior only.
                # Feature pooling, soft assignments and feedback still depend on h.
                p0 = self.region_prior / self.region_prior.sum(0, keepdim=True).clamp_min(1e-6)
                coarse = p0.T @ a @ p0
                coarse = coarse / coarse.sum(-1, keepdim=True).clamp_min(1e-6)
                ar = coarse.clamp_min(1e-8).log().softmax(-1)
            else:
                coarse = p.transpose(-1, -2) @ a @ p
                coarse = coarse / coarse.sum(-1, keepdim=True).clamp_min(1e-6)
                region_desc = F.normalize(r.float(), dim=-1, eps=1e-6)
                q = F.normalize(self.region_query(region_desc), dim=-1, eps=1e-6)
                correction = 0.25 * (q @ q.transpose(-1, -2))
                ar = (coarse.clamp_min(1e-8).log() + correction).softmax(-1)
        r = r + self.region_gamma.to(r.dtype) * F.elu(self.region_message(ar.to(r.dtype) @ r))
        broadcast = s.to(r.dtype) @ r
        with torch.autocast(device_type=h.device.type, enabled=False):
            route = torch.cat((F.normalize(h.float(), dim=-1, eps=1e-6),
                               F.normalize(broadcast.float(), dim=-1, eps=1e-6)), -1)
            feedback_gate = 0.25 * self.feedback_score(route).sigmoid()
        h = h + feedback_gate.to(h.dtype) * F.elu(self.feedback(broadcast))
        return h, r, dict(graphs=a, region_graphs=ar, assignments=s, pool_weights=p,
                          feedback_gates=feedback_gate, region_graph_priors=coarse)


class HierarchicalBandBranch(nn.Module):
    """Combine two attention readouts and two signed spatial projections."""

    def __init__(self, priors, graph_mode="dynamic"):
        super().__init__()
        self.encoder = CompactTemporalEncoder()
        self.hierarchy = ConstrainedHierarchy(priors, graph_mode)
        self.channel_attention = nn.Linear(32, 1, bias=False)
        self.region_attention = nn.Linear(32, 1, bias=False)
        self.signed_weight = nn.Parameter(torch.empty(2, priors["xyz"].shape[0]))
        nn.init.kaiming_uniform_(self.signed_weight, a=math.sqrt(5))
        self.project = nn.Sequential(nn.Linear(128, 64), nn.ELU(), nn.Dropout(0.5))

    def forward(self, x):
        h = self.encoder(x, self.hierarchy.xyz)
        correlation = waveform_correlation(x) if self.hierarchy.graph_mode == "dynamic" else None
        h, regions, diagnostic = self.hierarchy(h, correlation)
        with torch.autocast(device_type=h.device.type, enabled=False):
            channel_desc = F.normalize(h.float(), dim=-1, eps=1e-6)
            region_desc = F.normalize(regions.float(), dim=-1, eps=1e-6)
            channel_weights = self.channel_attention(channel_desc).softmax(1)
            region_weights = self.region_attention(region_desc).softmax(1)
        channel_readout = (h * channel_weights.to(h.dtype)).sum(1)
        region_readout = (regions * region_weights.to(regions.dtype)).sum(1)
        signed = torch.einsum("kc,bcd->bkd", self.signed_weight.to(h.dtype), h).flatten(1)
        feature = self.project(torch.cat((channel_readout, region_readout, signed), -1))
        diagnostic.update(channel_attention=channel_weights, region_attention=region_weights)
        return feature, diagnostic


class NonGraphBandBranch(nn.Module):
    """Replace the regional readout with the mean of the unpropagated nodes."""

    def __init__(self, original):
        super().__init__()
        self.register_buffer("xyz", original.hierarchy.xyz.clone())
        self.encoder = original.encoder
        self.channel_attention = original.channel_attention
        self.signed_weight = original.signed_weight
        self.project = original.project

    def forward(self, x):
        h = self.encoder(x, self.xyz)
        with torch.autocast(device_type=h.device.type, enabled=False):
            weights = self.channel_attention(F.normalize(h.float(), dim=-1, eps=1e-6)).softmax(1)
        attended = (h * weights.to(h.dtype)).sum(1)
        mean = h.mean(1)
        signed = torch.einsum("kc,bcd->bkd", self.signed_weight.to(h.dtype), h).flatten(1)
        feature = self.project(torch.cat((attended, mean, signed), -1))
        return feature, {"channel_attention": weights}


class BandDyGraph(nn.Module):
    """Classify 4-second, 128 Hz windows in the canonical order of a dataset.

    Input shape is [batch, electrodes, 512]. Logit index 0 denotes controls
    and index 1 denotes major depressive disorder. Set return_diagnostics
    to expose per-window evidence, sensor graphs and readout weights.
    """

    def __init__(self, dataset: str, *, variant: str = "E0", k: int = 6):
        super().__init__()
        if dataset not in LAYOUTS or variant not in VARIANTS:
            raise ValueError(f"Expected one of {tuple(LAYOUTS)} and one of {tuple(VARIANTS)}")
        if variant == "E4" and k != 6:
            raise ValueError("E4 has no neighbor graph")
        self.dataset = dataset
        self.variant = variant
        self.k = k
        layout = LAYOUTS[dataset]
        self.n_channels = layout.n_channels
        broadband, mode = VARIANTS[variant]
        self.bands = (("broadband", 1.0, 45.0),) if broadband else BANDS
        self.filterbank = FixedFilterBank(512)
        if broadband:
            # Summing complementary masks retains the same outer cutoffs.
            self.filterbank.masks = self.filterbank.masks.sum(0, keepdim=True)

        priors = sensor_priors(layout, k)
        self.region_names = priors["region_names"]
        self.branches = nn.ModuleList(
            HierarchicalBandBranch(priors, "dynamic" if mode == "none" else mode)
            for _ in self.bands
        )
        self.gate = None if broadband else DynamicBandGate(64)
        self.classifier = nn.Linear(len(self.bands) * 64, 2)
        if mode == "none":
            # Retain E0 initialization for shared layers without registering graph weights.
            self.branches = nn.ModuleList(NonGraphBandBranch(b) for b in self.branches)

    def contributions(self, features):
        """Decompose the MDD-minus-control logit margin into band terms and bias."""
        w = self.classifier.weight.float()
        bias = self.classifier.bias.float()
        # Features already include the gate scaling. Do not apply it again.
        terms = features.float() * (w[1] - w[0])
        return terms.reshape(-1, len(self.bands), 64).sum(-1), bias[1] - bias[0]

    def forward(self, x, return_features=False, return_diagnostics=False):
        if x.ndim != 3 or x.shape[1:] != (self.n_channels, 512):
            raise ValueError(f"Expected (batch, {self.n_channels}, 512), got {tuple(x.shape)}")
        spectrum = self.filterbank.spectrum(x)
        features, diagnostics = [], []
        for i, branch in enumerate(self.branches):
            feature, diagnostic = branch(self.filterbank.band(spectrum, i))
            features.append(feature)
            if return_diagnostics:
                diagnostics.append(diagnostic)

        features = torch.stack(features, 1)
        if self.gate is None:
            gates = torch.ones((x.shape[0], 1), device=x.device)
            fused = features[:, 0]
        else:
            gates = self.gate(features)
            scaled = (len(self.bands) * gates).to(features.dtype)
            fused = (features * scaled.unsqueeze(-1)).flatten(1)

        out = {"logits": self.classifier(fused)}
        if return_features or return_diagnostics:
            out.update(features=fused, band_features=features, band_gates=gates)
        if return_diagnostics:
            for key in diagnostics[0]:
                out[key] = torch.stack([d[key] for d in diagnostics], dim=1)
            if self.variant != "E4":
                out["graph_residuals"] = torch.stack([b.hierarchy.gamma for b in self.branches])
            out["band_contributions"], out["bias"] = self.contributions(fused)
        return out
