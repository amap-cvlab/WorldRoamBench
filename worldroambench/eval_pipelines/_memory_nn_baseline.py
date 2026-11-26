"""Nearest-neighbour distance operations."""

import numpy as np

import torch

WITHIN_SPLIT_SIZE = 5000

MAX_SAMPLES = 30000

def compute_within_nn(pts, split_size=WITHIN_SPLIT_SIZE, device=None):
    if device is None:
        device = torch.device("cuda:0")
    if len(pts) < 1000:
        return np.array([0.0])
    rng = np.random.default_rng(42)
    half = min(len(pts) // 2, split_size)
    idx_self = rng.choice(len(pts), half, replace=False)
    pts_self = pts[idx_self]
    pts_other = np.delete(pts, idx_self, axis=0)
    if len(pts_other) == 0:
        return np.array([0.0])
    idx_other = rng.choice(len(pts_other), min(len(pts_other), half), replace=False)
    pts_other = pts_other[idx_other]

    a = torch.from_numpy(pts_self).float().to(device)
    b = torch.from_numpy(pts_other).float().to(device)
    chunk = 5000
    dist_l = []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i+chunk].unsqueeze(0), b.unsqueeze(0)).squeeze(0)
        dist_l.append(d.min(dim=1)[0])
    del a, b
    torch.cuda.empty_cache()
    return torch.cat(dist_l).cpu().numpy()

def compute_cross_nn(pa, pb, max_samples=MAX_SAMPLES, device=None):
    if device is None:
        device = torch.device("cuda:0")
    rng = np.random.default_rng(42)
    idx_a = rng.choice(len(pa), min(len(pa), max_samples), replace=False)
    idx_b = rng.choice(len(pb), min(len(pb), max_samples), replace=False)
    a = torch.from_numpy(pa[idx_a]).float().to(device)
    b = torch.from_numpy(pb[idx_b]).float().to(device)
    chunk = 5000

    dist_a2b_l = []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i+chunk].unsqueeze(0), b.unsqueeze(0)).squeeze(0)
        dist_a2b_l.append(d.min(dim=1)[0])
    dist_a2b = torch.cat(dist_a2b_l)

    dist_b2a_l = []
    for i in range(0, len(b), chunk):
        d = torch.cdist(b[i:i+chunk].unsqueeze(0), a.unsqueeze(0)).squeeze(0)
        dist_b2a_l.append(d.min(dim=1)[0])
    dist_b2a = torch.cat(dist_b2a_l)

    del a, b
    torch.cuda.empty_cache()
    return dist_a2b.cpu().numpy(), dist_b2a.cpu().numpy()
