from __future__ import annotations

import importlib.util
import os
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch


DEFAULT_PTV3_REPO = Path(__file__).resolve().parents[2] / "third_party/point-transformer-v3"


def _bootstrap_ptv3_package(repo_dir: str):

    repo_dir = os.path.abspath(repo_dir)
    if not os.path.isdir(repo_dir):
        raise FileNotFoundError(f"PTv3 repo not found: {repo_dir}")
    if not os.path.isfile(os.path.join(repo_dir, "model.py")):
        raise FileNotFoundError(f"{repo_dir}/model.py missing")

    if "PointTransformerV3.model" in sys.modules:
        mod = sys.modules["PointTransformerV3.model"]
        return getattr(mod, "PointTransformerV3"), mod


    if "PointTransformerV3" not in sys.modules:
        pkg = types.ModuleType("PointTransformerV3")
        pkg.__path__ = [repo_dir]
        pkg.__package__ = "PointTransformerV3"
        sys.modules["PointTransformerV3"] = pkg


    if "PointTransformerV3.serialization" not in sys.modules:
        ser_dir = os.path.join(repo_dir, "serialization")
        ser_init = os.path.join(ser_dir, "__init__.py")
        spec = importlib.util.spec_from_file_location(
            "PointTransformerV3.serialization",
            ser_init,
            submodule_search_locations=[ser_dir],
        )
        ser = importlib.util.module_from_spec(spec)
        sys.modules["PointTransformerV3.serialization"] = ser
        spec.loader.exec_module(ser)

    spec = importlib.util.spec_from_file_location(
        "PointTransformerV3.model", os.path.join(repo_dir, "model.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["PointTransformerV3.model"] = mod
    spec.loader.exec_module(mod)
    return mod.PointTransformerV3, mod


def _strip_state_dict_prefixes(state_dict: dict, extra_prefixes=()) -> "OrderedDict":

    prefixes = list(extra_prefixes) + [
        "module.",
        "model.",
        "backbone.",
        "ptv3.",
        "point_encoder.",
    ]
    cleaned = OrderedDict()
    for k, v in state_dict.items():
        nk = k

        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if nk.startswith(p):
                    nk = nk[len(p):]
                    changed = True
                    break
        cleaned[nk] = v
    return cleaned


def _load_ckpt(checkpoint_path: str) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt
    raise RuntimeError(f"Unsupported checkpoint format: {type(ckpt)}")


class PTv3Descriptor:
    """Callable: __call__(xyz_np, rgb_np=None) -> (N, D) np.float32."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        grid_size: float,
        in_channels: int,
        coord_normalize: bool,
        max_points: Optional[int],
    ):
        self.model = model.eval()
        self.device = device
        self.grid_size = float(grid_size)
        self.in_channels = int(in_channels)
        self.coord_normalize = bool(coord_normalize)
        self.max_points = max_points

        if hasattr(self.model, "shuffle_orders"):
            self.model.shuffle_orders = False

    def _prepare(
        self,
        xyz: np.ndarray,
        rgb: Optional[np.ndarray],
        normal: Optional[np.ndarray] = None,
    ) -> "tuple[dict, np.ndarray]":
        xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float32).reshape(-1, 3))
        n_orig = len(xyz)
        if n_orig == 0:
            raise ValueError("empty point cloud")


        keep_idx = np.arange(n_orig, dtype=np.int64)
        if self.max_points is not None and n_orig > self.max_points:
            rng = np.random.default_rng(0)
            keep_idx = rng.choice(n_orig, self.max_points, replace=False)
            xyz = xyz[keep_idx]
            if rgb is not None:
                rgb = np.asarray(rgb).reshape(-1, 3)[keep_idx]
            if normal is not None:
                normal = np.asarray(normal).reshape(-1, 3)[keep_idx]
        n = len(xyz)

        coord_t = torch.from_numpy(xyz).to(self.device)

        coord_min = coord_t.min(dim=0).values
        coord_local = coord_t - coord_min


        if rgb is None:
            rgb_t = torch.full((n, 3), 0.5, device=self.device, dtype=torch.float32)
        else:
            rgb_np = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
            if rgb_np.max() > 1.5:
                rgb_np = rgb_np / 255.0
            rgb_t = torch.from_numpy(np.clip(rgb_np, 0.0, 1.0)).to(self.device)

        if self.in_channels == 6:

            if normal is None:
                normal_t = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
                normal_t[:, 2] = 1.0
            else:
                normal_np = np.asarray(normal, dtype=np.float32).reshape(-1, 3)
                normal_t = torch.from_numpy(normal_np).to(self.device)

                norm = normal_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                normal_t = normal_t / norm
            feat = torch.cat([rgb_t, normal_t], dim=-1)   # (N, 6) = color ⊕ normal
        elif self.in_channels == 3:

            if self.coord_normalize:
                scale = float(coord_local.abs().max().item()) + 1e-6
                feat = coord_local / scale
            else:
                feat = coord_local
        else:
            raise ValueError(
                f"PTv3Descriptor supports only in_channels=3 or 6; got {self.in_channels}"
            )

        data_dict = {
            "coord": coord_local,
            "feat": feat,
            "grid_size": torch.tensor(self.grid_size, device=self.device),
            "offset": torch.tensor([n], device=self.device, dtype=torch.long),
        }
        return data_dict, keep_idx

    @torch.inference_mode()
    def __call__(
        self,
        xyz: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        data_dict, keep_idx = self._prepare(xyz, rgb, normal)
        try:
            out_point = self.model(data_dict)
        except Exception as e:
            raise RuntimeError(f"PTv3 forward failed: {e}") from e
        feats = out_point["feat"]
        feats_np = feats.detach().float().cpu().numpy().astype(np.float32)


        if len(keep_idx) != self._last_input_n:
            feats_np = self._scatter_back(
                feats_np, keep_idx, self._last_input_n,
                self._last_input_xyz, xyz[keep_idx],
            )
        return feats_np


    @torch.inference_mode()
    def _scatter_back(
        self,
        sub_feats: np.ndarray,
        sub_indices: np.ndarray,
        full_n: int,
        full_xyz: np.ndarray,
        sub_xyz: np.ndarray,
    ) -> np.ndarray:
        print(f"          [scatter_back] Computing cdist matrix: {full_n} x {len(sub_xyz)} "
              f"= {full_n * len(sub_xyz) / 1e6:.1f}M elements ...", flush=True)
        _t_cd = time.time()
        full = torch.from_numpy(full_xyz).to(self.device)
        sub = torch.from_numpy(sub_xyz).to(self.device)
        feats_t = torch.from_numpy(sub_feats).to(self.device)

        d = torch.cdist(full.unsqueeze(0), sub.unsqueeze(0)).squeeze(0)
        nn_idx = d.argmin(dim=1)
        result = feats_t[nn_idx].cpu().numpy().astype(np.float32)
        print(f"          [scatter_back] cdist+argmin completed in {time.time() - _t_cd:.3f}s", flush=True)
        return result


def load_descriptor_model(checkpoint: str, *, device: Optional[str] = None):
    if not checkpoint or not os.path.isfile(checkpoint):
        raise FileNotFoundError('PTv3 checkpoint is required')
    repo_dir = str(DEFAULT_PTV3_REPO)
    in_channels, grid_size = 6, 0.02
    coord_normalize, enable_flash, max_points = True, True, 200_000
    PTv3, _ = _bootstrap_ptv3_package(repo_dir)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cpu":

        raise RuntimeError(
            "PTv3 requires spconv and flash-attn on CUDA (current device=cpu)."
        )

    kwargs = dict(
        in_channels=in_channels,
        cls_mode=False,
        shuffle_orders=False,
        enable_flash=enable_flash,
    )
    model = PTv3(**kwargs)
    raw = _load_ckpt(checkpoint)
    cleaned = _strip_state_dict_prefixes(raw)
    missing, _ = model.load_state_dict(cleaned, strict=False)
    if missing:
        raise RuntimeError(f"PTv3 checkpoint is missing {len(missing)} model entries")

    model = model.to(device)
    desc = _DescriptorWithCache(
        model=model,
        device=device,
        grid_size=grid_size,
        in_channels=in_channels,
        coord_normalize=coord_normalize,
        max_points=max_points,
    )
    return desc


class _DescriptorWithCache(PTv3Descriptor):
    @torch.inference_mode()
    def __call__(
        self,
        xyz: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float32).reshape(-1, 3))
        self._last_input_n = len(xyz)
        self._last_input_xyz = xyz
        return super().__call__(xyz, rgb, normal)
