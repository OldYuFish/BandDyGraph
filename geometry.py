"""Scalp coordinates, region membership and candidate edges for the two layouts."""

from dataclasses import dataclass

import mne
import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Layout:
    montage: str
    ch_names: tuple[str, ...]

    @property
    def n_channels(self):
        return len(self.ch_names)

    def make_montage(self):
        # MNE renamed the original 10-20 montage in 1.13.
        name = self.montage
        if name == "standard_1020" and "colin27_1020" in mne.channels.get_builtin_montages():
            name = "colin27_1020"
        return mne.channels.make_standard_montage(name)


LAYOUTS = {
    "modma": Layout("GSN-HydroCel-128", tuple(f"E{i}" for i in range(1, 129))),
    "padic": Layout(
        "standard_1020",
        tuple("Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()),
    ),
}


HYDROCEL128_COARSE_REGION_GROUPS = {
    "frontal": [
        "E1", "E2", "E3", "E4", "E5", "E8", "E9", "E10", "E11", "E12",
        "E14", "E15", "E16", "E17", "E18", "E19", "E20", "E21", "E22", "E23",
        "E24", "E25", "E26", "E27", "E28", "E32", "E33", "E117", "E118", "E122",
        "E123", "E124", "E125", "E126", "E127", "E128",
    ],
    "central": [
        "E6", "E7", "E13", "E29", "E30", "E31", "E36", "E37", "E42",
        "E55", "E80", "E87", "E93", "E104", "E105", "E106", "E111", "E112",
    ],
    "temporal": [
        "E34", "E35", "E38", "E39", "E40", "E41", "E43", "E44", "E45", "E46",
        "E48", "E49", "E50", "E51", "E56", "E57", "E97", "E100", "E101", "E102",
        "E103", "E107", "E108", "E109", "E110", "E113", "E114", "E115", "E116",
        "E119", "E120", "E121",
    ],
    "parietal": [
        "E47", "E52", "E53", "E54", "E60", "E61", "E62", "E67",
        "E72", "E77", "E78", "E79", "E85", "E86", "E92", "E98",
    ],
    "occipital": [
        "E58", "E59", "E63", "E64", "E65", "E66", "E68", "E69", "E70", "E71",
        "E73", "E74", "E75", "E76", "E81", "E82", "E83", "E84", "E88", "E89",
        "E90", "E91", "E94", "E95", "E96", "E99",
    ],
}

STANDARD1020_19_COARSE_REGION_GROUPS = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["C3", "Cz", "C4"],
    "temporal": ["T7", "T8"],
    "parietal": ["P7", "P3", "Pz", "P4", "P8"],
    "occipital": ["O1", "O2"],
}


def sensor_priors(spec: Layout, k: int = 6):
    """Connect self, k nearest electrodes and one site per other scalp region."""
    if type(k) is not int or not 1 <= k < spec.n_channels:
        raise ValueError(f"k must be between 1 and {spec.n_channels - 1}")
    montage = spec.make_montage()
    positions = montage.get_positions()["ch_pos"]
    xyz = torch.from_numpy(np.stack([positions[c] for c in spec.ch_names]).astype(np.float32))
    distance = torch.cdist(xyz, xyz)
    scale = distance[distance > 0].median()
    xyz, distance = xyz / scale, distance / scale
    groups = {
        "GSN-HydroCel-128": HYDROCEL128_COARSE_REGION_GROUPS,
        "standard_1020": STANDARD1020_19_COARSE_REGION_GROUPS,
    }[spec.montage]
    region_names = list(groups)
    lookup = {ch: i for i, members in enumerate(groups.values()) for ch in members}
    labels = torch.tensor([lookup[c] for c in spec.ch_names])
    prior = F.one_hot(labels, len(region_names)).float()
    same_region = (labels[:, None] == labels[None, :]).float()
    candidate = torch.eye(spec.n_channels, dtype=torch.bool)
    offdiag = distance.clone()
    offdiag.fill_diagonal_(float("inf"))
    nearest = offdiag.argsort(dim=-1, stable=True)[:, :k]
    candidate.scatter_(1, nearest, True)
    for i in range(spec.n_channels):
        for r in range(len(region_names)):
            if r == int(labels[i]):
                continue
            members = torch.where(labels == r)[0]
            neighbor = members[torch.argmin(distance[i, members])]
            candidate[i, neighbor] = True
    # The candidate mask is symmetric. Row-normalized edge weights need not be.
    candidate = candidate | candidate.T

    # Restrict assignment to the home region and the nearest alternative centroid.
    centroids = prior.T @ xyz / prior.sum(0)[:, None]
    region_distance = torch.cdist(xyz, centroids).square()
    other = region_distance.clone()
    other.scatter_(1, labels[:, None], float("inf"))
    assignment_mask = prior.bool()
    assignment_mask.scatter_(1, other.argmin(-1, keepdim=True), True)
    return dict(xyz=xyz, distance_squared=distance.square(), same_region=same_region,
                candidate_mask=candidate, region_prior=prior,
                assignment_mask=assignment_mask, assignment_logits=-region_distance,
                region_names=region_names)
