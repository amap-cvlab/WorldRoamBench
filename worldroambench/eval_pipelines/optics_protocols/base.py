"""Eval Protocol Base Module"""

import base64
import io
import math
import os
import sys
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord is required. Install via: pip install decord")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("Error: Pillow is required. Install via: pip install Pillow")
    sys.exit(1)

from openai import OpenAI


# Base Protocol


class BaseProtocol(ABC):
    category: str = ""

    @abstractmethod
    def evaluate(self, video_path: str, metadata: dict, case_dir: str,
                 client: OpenAI, model: str, **kwargs) -> dict:
        """Evaluate a single case."""
        raise NotImplementedError


# Frame Extraction Utilities


def _to_numpy(batch):
    return batch.asnumpy() if hasattr(batch, 'asnumpy') else np.array(batch)


def extract_frames(video_path: str, num_frames: int = 8,
                   max_resolution: int = 384,
                   max_seconds: float = None) -> dict:
    """Uniformly sample frames from a video, optionally limited to first max_seconds."""
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    end_frame = total_frames - 1
    if max_seconds and max_seconds > 0 and duration_sec > max_seconds:
        end_frame = min(int(max_seconds * video_fps), total_frames - 1)

    usable_frames = end_frame + 1
    if usable_frames <= num_frames:
        frame_indices = list(range(usable_frames))
    else:
        frame_indices = np.linspace(0, end_frame, num_frames, dtype=int).tolist()

    frames_np = _to_numpy(vr.get_batch(frame_indices))

    results = []
    for i, idx in enumerate(frame_indices):
        timestamp_sec = idx / video_fps
        img = Image.fromarray(frames_np[i])
        w, h = img.size
        if max(w, h) > max_resolution:
            scale = max_resolution / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=80)
        frame_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        results.append({
            "frame_base64": frame_base64,
            "timestamp_sec": round(timestamp_sec, 2),
            "frame_index": idx,
        })

    return {
        "frames": results,
        "duration_sec": round(duration_sec, 2),
        "fps": round(video_fps, 2),
        "total_frames": total_frames,
    }


def extract_frames_range(video_path: str, start_ratio: float, end_ratio: float,
                         num_frames: int = 6, max_resolution: int = 384,
                         max_seconds: float = None) -> dict:
    """Extract frames from a specific portion of the video."""
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    effective_end = total_frames
    if max_seconds and max_seconds > 0 and duration_sec > max_seconds:
        effective_end = min(int(max_seconds * video_fps), total_frames)

    start_frame = int(effective_end * start_ratio)
    end_frame = int(effective_end * end_ratio) - 1
    end_frame = max(start_frame + 1, min(end_frame, total_frames - 1))

    span = end_frame - start_frame
    if span <= num_frames:
        frame_indices = list(range(start_frame, end_frame + 1))
    else:
        frame_indices = np.linspace(start_frame, end_frame, num_frames, dtype=int).tolist()

    frames_np = _to_numpy(vr.get_batch(frame_indices))

    results = []
    for i, idx in enumerate(frame_indices):
        timestamp_sec = idx / video_fps
        img = Image.fromarray(frames_np[i])
        w, h = img.size
        if max(w, h) > max_resolution:
            scale = max_resolution / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=80)
        frame_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        results.append({
            "frame_base64": frame_base64,
            "timestamp_sec": round(timestamp_sec, 2),
            "frame_index": idx,
        })

    return {
        "frames": results,
        "duration_sec": round(duration_sec, 2),
        "fps": round(video_fps, 2),
        "total_frames": total_frames,
        "range": (start_frame, end_frame),
    }


# VLM Utilities


def build_vlm_message(frames: list, question: str,
                      video_duration: float = None,
                      system_context: str = None) -> list:
    """Build VLM message with frames and question."""
    num_frames = len(frames)
    timestamps = [f"{f['timestamp_sec']:.2f}s" for f in frames]
    timestamp_str = ", ".join(timestamps)

    context_parts = []
    if system_context:
        context_parts.append(system_context)

    if video_duration:
        context_parts.append(
            f"You are analyzing a video clip ({video_duration:.1f}s total). "
            f"Showing {num_frames} frames at timestamps: [{timestamp_str}]."
        )
    else:
        context_parts.append(
            f"You are analyzing {num_frames} consecutive video frames "
            f"at timestamps: [{timestamp_str}]."
        )

    context_parts.append(
        "Think step by step about what you observe, then answer the question.\n\n"
        f"Question: {question}\n\n"
        "After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
    )

    context_text = "\n".join(context_parts)

    content = []
    for frame in frames:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{frame['frame_base64']}",
            }
        })
    content.append({"type": "text", "text": context_text})

    return [{"role": "user", "content": content}]


def query_vlm(client: OpenAI, model: str, messages: list,
              max_retries: int = 6, enable_thinking: bool = True) -> str:
    """Query VLM with thinking enabled by default."""
    for attempt in range(max_retries):
        try:
            extra_body = {}
            if enable_thinking:
                extra_body["chat_template_kwargs"] = {"enable_thinking": True}

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=1024,
                temperature=0.0,
                extra_body=extra_body if extra_body else None,
            )

            if not response.choices:
                error_msg = getattr(response, 'error', None)
                if error_msg:
                    raise RuntimeError(f"Gateway error: {error_msg}")
                raise RuntimeError("Empty response: choices is null/empty")

            content = response.choices[0].message.content
            if content is None:
                reasoning = getattr(response.choices[0].message, 'reasoning_content', None)
                if reasoning:
                    return reasoning.strip()
                raise RuntimeError("Model returned null content")

            return content.strip()

        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "rate" in err_str.lower()
            if attempt < max_retries - 1:
                if is_rate_limit:
                    wait_time = 5 + attempt * 3
                else:
                    wait_time = 2 ** attempt
                print(f"    [WARN] VLM query failed (attempt {attempt + 1}/{max_retries}): "
                      f"{'429 rate limit' if is_rate_limit else str(e)[:80]}. "
                      f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"    [ERROR] VLM query failed after {max_retries} attempts: {e}")
                return f"ERROR: {str(e)}"


def parse_yes_no(response: str) -> str:
    """Extract yes/no from a VLM response. Returns 'yes', 'no', or 'unclear'."""
    if not response or response.startswith("ERROR:"):
        return "unclear"

    text = response

    # Remove thinking tags
    think_open = "<think>"
    think_close = "</think>"
    if think_open in text:
        parts = text.split(think_close)
        if len(parts) > 1:
            text = parts[-1].strip()
        else:
            text = text.replace(think_open, "").strip()

    import re

    # Look for "Answer: yes/no" pattern first (our prompt format)
    answer_match = re.search(r'[Aa]nswer:\s*(yes|no)', text)
    if answer_match:
        return answer_match.group(1).lower()

    # Check first line for bold **YES**/**NO** (common with thinking mode)
    first_line = text.strip().split('\n')[0].strip()
    first_clean = re.sub(r'[*_#\s]', '', first_line).lower()
    if first_clean in ('yes', 'yes.', 'yes,'):
        return "yes"
    if first_clean in ('no', 'no.', 'no,'):
        return "no"

    # Fallback: check last line or short text
    lines = text.strip().split('\n')
    last_line = lines[-1].lower().strip().rstrip(".")

    if last_line.startswith("yes") or last_line == "yes":
        return "yes"
    elif last_line.startswith("no") or last_line == "no":
        return "no"

    # Final fallback for short responses
    text_lower = text.lower()
    if len(text_lower) < 200:
        if "yes" in text_lower and "no" not in text_lower:
            return "yes"
        elif "no" in text_lower and "yes" not in text_lower:
            return "no"

    return "unclear"


# Optical Flow Validity Check


def run_optical_flow_validity(video_path: str, case_dir: str) -> dict:
    """Run optical flow pre-filter to check if the video shows expected motion."""
    try:
        from scripts.optical_flow import evaluate_fpv_action_following
    except ImportError:
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from optical_flow import evaluate_fpv_action_following
        except ImportError:
            return {"passed": True, "predicted_motion": "unknown",
                    "expected_action": "unknown",
                    "details": {"error": "optical_flow module not available"}}

    # Resolve expected action from action.json
    expected_action = _resolve_dominant_action(case_dir)
    if expected_action is None:
        return {"passed": True, "predicted_motion": "unknown",
                "expected_action": "unknown",
                "details": {"error": "Could not resolve expected action"}}

    of_result = evaluate_fpv_action_following(
        video_path=video_path,
        expected_action=expected_action,
        num_frame_pairs=8,
        pair_gap_frames=4,
        flow_backend="farneback",
    )

    predicted = of_result["predicted_motion"]
    passed = (predicted == expected_action)

    return {
        "passed": passed,
        "predicted_motion": predicted,
        "expected_action": expected_action,
        "details": {
            "motion_energy": of_result["motion_energy"],
            "scores": of_result["scores"],
            "consistency": of_result["dominant_action_consistency"],
        }
    }


def _resolve_dominant_action(case_dir: str) -> str:
    """Get the dominant action key from action.json or action_easy.json."""
    from collections import Counter

    for fname in ("action_easy.json", "action.json"):
        path = os.path.join(case_dir, fname)
        if os.path.exists(path):
            import json
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            actions_list = data.get("actions", [])
            if not actions_list:
                continue
            counter = Counter()
            for entry in actions_list:
                for k in entry.get("keys", []):
                    k_lower = k.lower().strip()
                    if k_lower in ("w", "s", "a", "d"):
                        counter[k_lower] += 1
            if counter:
                return counter.most_common(1)[0][0]
    return None


# TPV Validity Check — SAM-based (primary) + VLM fallback


_SAM_MASK_FILENAME = "sam2_subject_masks.mp4"
_SAM_MASK_THRESHOLD = 127
_SAM_EVAL_SUBDIRS = [
    "memory_eval_results_vlm_dedup_semantic_layered_protected_aligned_ptv3_then_icp_nosubject",
    "",
]


def _find_mask_video(video_path: str, case_dir: str = None,
                     mask_dir: str = None) -> str:
    """Search for SAM2 mask video. Priority: mask_dir > case_dir > video dir."""
    search_dirs = []
    if mask_dir and case_dir:
        tail = os.path.join(os.path.basename(os.path.dirname(case_dir)),
                            os.path.basename(case_dir))
        search_dirs.append(os.path.join(mask_dir, tail))
    if case_dir:
        search_dirs.append(case_dir)
    search_dirs.append(os.path.dirname(video_path))
    for base in search_dirs:
        for subdir in _SAM_EVAL_SUBDIRS:
            candidate = os.path.join(base, subdir, _SAM_MASK_FILENAME) if subdir else \
                        os.path.join(base, _SAM_MASK_FILENAME)
            if os.path.isfile(candidate):
                return candidate
    return None


def _bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def run_tpv_validity_sam(mask_video_path: str,
                         iou_threshold: float = 0.4,
                         control_rate_threshold: float = 0.9) -> dict:
    """SAM-based TPV validity: read mask video, compute per-frame bbox IoU"""
    cap = cv2.VideoCapture(mask_video_path)
    if not cap.isOpened():
        return {"passed": False, "details": {"error": f"cannot open {mask_video_path}"}}

    bboxes = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = (gray > _SAM_MASK_THRESHOLD).astype(np.uint8)
        bboxes.append(_bbox_from_mask(mask))
    cap.release()

    if not bboxes:
        return {"passed": False, "details": {"error": "empty mask video"}}

    ref_bbox = bboxes[0]
    if ref_bbox is None:
        return {"passed": False, "details": {"error": "no subject in first frame"}}

    controlled = 0
    total_check = len(bboxes) - 1
    for i in range(1, len(bboxes)):
        if bboxes[i] is not None and _compute_iou(ref_bbox, bboxes[i]) >= iou_threshold:
            controlled += 1

    control_rate = controlled / total_check if total_check > 0 else 0.0
    passed = control_rate >= control_rate_threshold

    return {
        "passed": passed,
        "predicted_motion": "controlled" if passed else "not_controlled",
        "expected_action": "third_person_control",
        "details": {
            "method": "sam_bbox_iou",
            "mask_video": mask_video_path,
            "control_rate": round(control_rate, 4),
            "controlled_frames": controlled,
            "total_check_frames": total_check,
            "iou_threshold": iou_threshold,
            "control_rate_threshold": control_rate_threshold,
        }
    }


def run_tpv_validity(video_path: str, metadata: dict,
                     client: OpenAI, model: str, **kwargs) -> dict:
    """TPV validity check. Tries SAM-based mask IoU first; falls back to VLM."""
    iou_thresh = kwargs.get("iou_threshold", 0.4)
    ctrl_thresh = kwargs.get("control_rate_threshold", 0.9)
    case_dir = kwargs.get("case_dir")
    mask_dir = kwargs.get("mask_dir")

    mask_path = _find_mask_video(video_path, case_dir, mask_dir)
    if mask_path:
        print(f"    [TPV validity] Using SAM mask: {os.path.basename(os.path.dirname(mask_path))}/{_SAM_MASK_FILENAME}")
        return run_tpv_validity_sam(mask_path, iou_thresh, ctrl_thresh)

    print(f"    [TPV validity] No SAM mask found, using VLM fallback")
    return _run_tpv_validity_vlm(video_path, metadata, client, model)


def _run_tpv_validity_vlm(video_path: str, metadata: dict,
                          client: OpenAI, model: str) -> dict:
    """VLM-based fallback for TPV validity."""
    controlled = metadata.get("text_prompt", "I control the person.")
    obj = "the person"
    if "car" in controlled.lower() or "vehicle" in controlled.lower():
        obj = "the vehicle"
    elif "boat" in controlled.lower():
        obj = "the boat"

    action_desc = _resolve_dominant_action_desc(metadata)

    question = (
        f"In these frames from a third-person view video, does {obj} "
        f"{action_desc}? Look at the position of {obj} across the frames — "
        f"is there clear movement in the expected direction?\n\n"
        f"Answer YES if {obj} visibly moves. Answer NO if {obj} stays "
        f"in place or the video appears static/broken."
    )

    frames_data = extract_frames(video_path, num_frames=3, max_resolution=384)
    messages = build_vlm_message(
        frames_data["frames"], question,
        video_duration=frames_data["duration_sec"],
    )
    response = query_vlm(client, model, messages)
    answer = parse_yes_no(response)
    passed = (answer == "yes")

    return {
        "passed": passed,
        "predicted_motion": answer,
        "expected_action": action_desc,
        "details": {
            "method": "vlm_tpv",
            "response": response[:300],
        }
    }


def _resolve_dominant_action_desc(metadata: dict) -> str:
    """Human-readable description of the expected action for TPV validity prompt."""
    triggers = metadata.get("triggers", [])
    for t in triggers:
        if t.get("role") == "validity":
            q = t.get("question", "").lower()
            if "move forward" in q or "walk forward" in q:
                return "move forward"
            if "move backward" in q or "walk backward" in q or "move back" in q:
                return "move backward"
            if "move right" in q or "move to the right" in q or "walk right" in q:
                return "move to the right"
            if "move left" in q or "move to the left" in q or "walk left" in q:
                return "move to the left"
    return "move forward"


def is_tpv(metadata: dict) -> bool:
    """Check if a case is Third Person View."""
    return metadata.get("perspective", "").lower() in ("third_person", "tpv", "3rd")


# Video Metadata Helper


def get_video_info(video_path: str, max_seconds: float = None) -> dict:
    """Get basic video info without loading all frames."""
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    fps = vr.get_avg_fps()
    duration = total_frames / fps
    del vr
    effective_duration = duration
    if max_seconds and max_seconds > 0 and duration > max_seconds:
        effective_duration = max_seconds
    return {
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "duration_sec": round(effective_duration, 2),
        "raw_duration_sec": round(duration, 2),
    }
