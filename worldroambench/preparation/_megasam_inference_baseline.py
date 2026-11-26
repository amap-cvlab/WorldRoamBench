"""MegaSAM/DAv3 inference for a single video."""

import cv2,os,subprocess,sys,tempfile,time,shutil,json

from pathlib import Path

import numpy as np

import torch

def _patch_xformers_for_rocm():
    """ROCm workaround: pip depth_anything_3 calls xformers.ops.SwiGLU"""
    if getattr(torch.version, "hip", None) is None:
        return
    try:
        import xformers.ops as _xops
        import torch.nn as _nn
        import torch.nn.functional as F

        class _SwiGLU_PyTorch(_nn.Module):
            def __init__(self, in_features, hidden_features=None, out_features=None, bias=True):
                super().__init__()
                out_features = out_features or in_features
                hidden_features = hidden_features or in_features
                self.w12 = _nn.Linear(in_features, 2 * hidden_features, bias=bias)
                self.w3 = _nn.Linear(hidden_features, out_features, bias=bias)

            def forward(self, x):
                x12 = self.w12(x)
                x1, x2 = x12.chunk(2, dim=-1)
                return self.w3(F.silu(x1) * x2)

        _xops.SwiGLU = _SwiGLU_PyTorch

        def _mha_sdpa(q, k, v, attn_bias=None, **_kw):
            t = q.dim() == 4
            if t:
                q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            return out.transpose(1, 2) if t else out

        _xops.memory_efficient_attention = _mha_sdpa
    except Exception:
        pass

def _load_depth_anything3_model(da3_model_path: str, device: str):
    """Load DA3 model with fallback for safetensors-only checkpoints."""
    _patch_xformers_for_rocm()
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as e:
        raise ImportError(
            "Please install depth_anything_3 to use DA3 pose extraction. "
            "Try: cd vipe && pip install --no-build-isolation -e .[dav3]"
        ) from e

    try:
        model = DepthAnything3.from_pretrained(da3_model_path)
        return model.to(device).eval()
    except FileNotFoundError as e:
        safetensors_path = os.path.join(da3_model_path, "model.safetensors")
        config_path = os.path.join(da3_model_path, "config.json")
        if not (os.path.isfile(safetensors_path) and os.path.isfile(config_path)):
            raise

        try:
            from safetensors.torch import load_file as safe_load_file
        except ImportError as import_err:
            raise ImportError(
                "DA3 checkpoint is safetensors-only. Please `pip install safetensors`."
            ) from import_err

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model_name = cfg.get("model_name", "da3-giant")

        model = DepthAnything3(model_name=model_name)
        state_dict = safe_load_file(safetensors_path, device="cpu")
        model.load_state_dict(state_dict, strict=True)
        return model.to(device).eval()

def compute_stride(video_path, target_fps=15, stride=4):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()
    if stride is None:
        stride = max(1, int(fps / target_fps))
    return stride, fps, fps / stride

def extract_frames(video_path, frames_dir, stride=1):
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    idx, saved = 0, 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            cv2.imwrite(str(frames_dir / f"{saved:05d}.jpg"), frame)
            saved += 1
        idx += 1
    cap.release()
    return saved

def setup_env(device=None):
    env = os.environ.copy()
    if device is not None and "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(device)


    pp = [
        str(MEGASAM_ROOT / "Depth-Anything"),
        str(MEGASAM_ROOT / "UniDepth"),
        str(MEGASAM_ROOT / "base"),
        str(MEGASAM_ROOT / "base" / "droid_slam"),
        env.get("PYTHONPATH", ""),
    ]
    env["PYTHONPATH"] = ":".join(p for p in pp if p)

    torch_home = WEIGHTS_DIR / "torch_home"
    hub_dir = torch_home / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    dinov2_src = WEIGHTS_DIR / "torch_hub_checkpoints"
    dinov2_dst = hub_dir / "facebookresearch_dinov2_main"
    if dinov2_src.exists() and not dinov2_dst.exists():
        os.symlink(str(dinov2_src), str(dinov2_dst))

    ckpt_src = WEIGHTS_DIR / "torch_hub_checkpoints"
    ckpt_dst = hub_dir / "checkpoints"
    if ckpt_src.exists() and not ckpt_dst.exists():
        os.symlink(str(ckpt_src), str(ckpt_dst))

    env["TORCH_HOME"] = str(torch_home)
    env["HF_HOME"] = str(WEIGHTS_DIR / "huggingface")

    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


    import torch
    torch_lib = str(Path(torch.__path__[0]) / "lib")
    try:
        import nvidia.cuda_runtime
        cuda_rt_lib = str(Path(nvidia.cuda_runtime.__file__).parent / "lib")
    except ImportError:
        cuda_rt_lib = ""
    ld_paths = [torch_lib, cuda_rt_lib, env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_paths if p)


    pp_parts = env["PYTHONPATH"].split(":")
    lietorch_path = str(MEGASAM_ROOT / "base" / "thirdparty" / "lietorch")
    if lietorch_path not in pp_parts:
        pp_parts.insert(0, lietorch_path)
        env["PYTHONPATH"] = ":".join(pp_parts)

    return env

def run_dav3_depth(frames_dir, mono_dir, metric_dir, device="0"):
    """Run DAv3 inference to produce mono (.npy) and metric (.npz) depth."""

    mono_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    model = _load_depth_anything3_model(DA3_MODEL_PATH, f"cuda:{device}")

    frame_paths = sorted(frames_dir.glob("*.jpg"))
    bgr_images = [cv2.imread(str(p)) for p in frame_paths]
    predictions = model.inference(bgr_images)

    del model
    import torch
    torch.cuda.empty_cache()

    depths = predictions.depth
    intrinsics_pred = predictions.intrinsics
    for i, fp in enumerate(frame_paths):
        stem = fp.stem
        depth = np.float32(depths[i])
        disp = np.float32(1.0 / (depth + 1e-8))

        np.save(str(mono_dir / f"{stem}.npy"), disp)

        h, w = depth.shape[:2]
        fx = float(intrinsics_pred[i][0, 0]) if intrinsics_pred is not None else w
        fov = float(np.rad2deg(2 * np.arctan(w / (2 * fx))))
        np.savez(str(metric_dir / f"{stem}.npz"), depth=depth, fov=fov)

    print(f"[INFO] DAv3 depth: {len(frame_paths)} frames -> {mono_dir}, {metric_dir}")

def run_single(video_path, output_path, device="0", target_fps=15.0,
               depth_backend="da1_unidepth"):
    video_path = Path(video_path).resolve()
    output_path = Path(output_path).resolve()
    scene_name = video_path.stem

    if not MEGASAM_ROOT.exists():
        print(f"[ERROR] MEGASAM_ROOT not found: {MEGASAM_ROOT}", file=sys.stderr)
        sys.exit(1)
    if depth_backend == "da1_unidepth" and not DA_CKPT.exists():
        print(f"[ERROR] DA checkpoint not found: {DA_CKPT}", file=sys.stderr)
        sys.exit(1)
    if not MEGASAM_CKPT.exists():
        print(f"[ERROR] MegaSAM checkpoint not found: {MEGASAM_CKPT}", file=sys.stderr)
        sys.exit(1)

    stride, orig_fps, eff_fps = compute_stride(video_path, target_fps)
    print(f"[INFO] {scene_name}: {orig_fps:.0f}fps -> stride={stride} -> {eff_fps:.1f}fps")

    env = setup_env(device)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"

    t0 = time.time()

    tmp_base = PROJECT_ROOT / "_megasam_tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"megasam_{scene_name}_", dir=str(tmp_base)) as td:
        tp = Path(td)
        frames_dir = tp / "frames" / scene_name
        mono_root = tp / "mono"
        mono_dir = mono_root / scene_name
        metric_root = tp / "metric"

        n = extract_frames(video_path, frames_dir, stride)
        print(f"[TIME] extract: {time.time() - t0:.1f}s ({n} frames)")

        def run_cmd(cmd):
            subprocess.run(cmd, cwd=str(MEGASAM_ROOT), env=env, check=True,
                           stdout=subprocess.DEVNULL)

        if depth_backend == "dav3":
            run_dav3_depth(frames_dir, mono_dir, metric_root / scene_name, device)
            print(f"[TIME] dav3_depth: {time.time() - t0:.1f}s")
        else:
            run_cmd([sys.executable, "Depth-Anything/run_videos.py",
                     "--encoder", "vitl", "--load-from", str(DA_CKPT),
                     "--img-path", str(frames_dir), "--outdir", str(mono_dir),
                     "--localhub"])

            run_cmd([sys.executable, "UniDepth/scripts/demo_mega-sam.py",
                     "--scene-name", scene_name, "--img-path", str(frames_dir),
                     "--outdir", str(metric_root)])

        tracking_cmd = [sys.executable, "camera_tracking_scripts/test_demo.py",
                        "--datapath", str(frames_dir), "--weights", str(MEGASAM_CKPT),
                        "--scene_name", scene_name, "--mono_depth_path", str(mono_root),
                        "--metric_depth_path", str(metric_root), "--disable_vis"]
        if depth_backend != "dav3":
            tracking_cmd.append("--opt_focal")
        run_cmd(tracking_cmd)

        npz_path = MEGASAM_ROOT / "outputs" / f"{scene_name}_droid.npz"
        if npz_path.exists():
            data = np.load(npz_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(output_path, cam_c2w=data["cam_c2w"],
                     camera_centers=data["cam_c2w"][:, :3, 3],
                     intrinsic=data["intrinsic"],
                     stride=stride, original_fps=orig_fps, effective_fps=eff_fps)
            npz_path.unlink()
            n_poses = data['cam_c2w'].shape[0]
            print(f"[DONE] {output_path} ({n_poses} poses, {time.time()-t0:.1f}s)")
        else:
            print(f"[FAIL] output not found: {npz_path}", file=sys.stderr)
            sys.exit(1)
