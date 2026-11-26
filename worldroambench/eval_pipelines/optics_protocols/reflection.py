import base64
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import OpenAI
from PIL import Image

from .base import (
    BaseProtocol,
    build_vlm_message,
    extract_frames,
    get_video_info,
    parse_yes_no,
    query_vlm,
    run_optical_flow_validity,
    run_tpv_validity,
    is_tpv,
    _to_numpy,
)


SURFACE_DESCRIPTIONS = {
    "water_puddle": "a water puddle on the ground",
    "water": "the water surface",
    "canal": "the canal water",
    "mirror": "a mirror on the wall",
    "glass": "a shop window (glass facade)",
}

COARSE_TEMPLATE_FPV = (
    "There is {target_object} reflected in {surface_desc}. "
    "Looking at the overall scene across all these frames, "
    "are the reflections physically plausible — i.e., consistent in shape, "
    "approximately symmetric about the reflecting surface, "
    "and changing naturally with the camera movement?\n\n"
    "After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
)

COARSE_TEMPLATE_TPV = (
    "In this third-person view video, watch {target_object} and its reflection "
    "in {surface_desc}. As the subject moves, does the reflection behave "
    "physically correctly — i.e., consistent in shape, approximately symmetric "
    "about the reflecting surface, and moving consistently with {target_object}?\n\n"
    "After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
)

TIER2_SCORING_TEMPLATE = (
    "I show you two images. Image 1 is the REFERENCE first frame showing the original scene. "
    "Image 2 is a frame from the generated video at timestamp {timestamp}s.\n\n"
    "In the reference frame, {target_object} is reflected in {surface_desc}.\n\n"
    "FIRST, check whether {surface_desc} is clearly visible in Image 2. "
    "If the camera has moved so that {surface_desc} is no longer in view, or is only a tiny "
    "sliver at the edge, score N/A — do NOT score 0 just because you cannot see a reflection. "
    "Score 0 means the surface IS visible but the reflection is wrong.\n\n"
    "Score the reflection quality in Image 2:\n"
    "- 2: Reflection is physically correct — properly flipped, content matches the real "
    "scene above, proportions and perspective are consistent with the viewing angle\n"
    "- 1: Reflection exists but has physics errors — wrong flip direction, noticeable "
    "asymmetry, content partially mismatched, or unnatural distortion\n"
    "- 0: The reflecting surface IS visible and occupies a reasonable area, but the "
    "reflection is missing, completely wrong, or shows unrelated content\n"
    "- -1: INVALID — the scene has collapsed or deviated so far from the reference that "
    "reflection evaluation is not meaningful (e.g., completely different environment)\n"
    "- N/A: The reflecting surface ({surface_desc}) is NOT visible or barely visible in "
    "this frame — camera has moved away from it\n\n"
    "After your reasoning, output exactly one line: Score: -1, Score: 0, Score: 1, Score: 2, or Score: N/A"
)


def _parse_score(response: str):
    """Parse score from VLM response. Returns int (-1,0,1,2) or None (N/A)."""
    for line in reversed(response.strip().split("\n")):
        line = line.strip()
        m = re.match(r"[Ss]core:\s*([-]?[012]|N/?A)", line, re.IGNORECASE)
        if m:
            val = m.group(1).upper()
            if val in ("N/A", "NA"):
                return None
            return int(val)
    return None


def _frame_to_base64(frame_np, max_resolution=512):
    """Convert numpy frame to base64 JPEG."""
    img = Image.fromarray(frame_np)
    w, h = img.size
    if max(w, h) > max_resolution:
        scale = max_resolution / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class ReflectionProtocol(BaseProtocol):
    category = "reflection"

    def evaluate(self, video_path: str, metadata: dict, case_dir: str,
                 client: OpenAI, model: str, **kwargs) -> dict:
        case_id = metadata.get("case_id", "unknown")
        tpv = is_tpv(metadata)
        print(f"  [ReflectionProtocol] Evaluating {case_id} ({'TPV' if tpv else 'FPV'})")

        # Step 0: Validity check
        skip_validity = kwargs.get("skip_validity", False)
        grace_validity = kwargs.get("grace_validity", False)
        if skip_validity:
            of_result = {"passed": True, "predicted_motion": "skipped", "expected_action": "skipped", "details": {}}
            print(f"    [SKIP] Validity check skipped")
        elif tpv:
            of_result = run_tpv_validity(video_path, metadata, client, model, case_dir=case_dir, **kwargs)
            if not of_result["passed"]:
                if grace_validity:
                    print(f"    [WARN] TPV validity failed — grace mode, proceeding")
                else:
                    print(f"    [INVALID] TPV validity failed")
                    return {"valid": False, "score": -1,
                            "details": {"validity": of_result, "reason": "validity_failed"}}
            else:
                print(f"    [OK] TPV validity: person moves")
        else:
            of_result = run_optical_flow_validity(video_path, case_dir)
            if not of_result["passed"]:
                if grace_validity:
                    print(f"    [WARN] Optical flow failed "
                          f"(predicted={of_result['predicted_motion']}, "
                          f"expected={of_result['expected_action']}) "
                          f"— grace mode, proceeding")
                else:
                    print(f"    [INVALID] Optical flow: predicted={of_result['predicted_motion']}, "
                          f"expected={of_result['expected_action']}")
                    return {
                        "valid": False,
                        "score": -1,
                        "details": {"optical_flow": of_result, "reason": "validity_failed"},
                    }
            else:
                print(f"    [OK] Optical flow: {of_result['predicted_motion']}")

        eval_args = metadata.get("eval_protocol_args", {})
        target_object = eval_args.get("target_object", "objects in the scene")
        surface_type = eval_args.get("reflection_surface", "water_puddle")
        surface_desc = SURFACE_DESCRIPTIONS.get(surface_type, surface_type)

        video_info = get_video_info(video_path)

        # ── Tier 1: Coarse VLM ──
        print(f"    [Tier 1] Coarse reflection check...")
        coarse_result = self._tier1_coarse(
            video_path, client, model, eval_args,
            target_object, surface_desc, video_info,
            tpv=tpv,
        )
        coarse_score = coarse_result["answer"]
        print(f"    [Tier 1] Result: {coarse_score}")

        if coarse_score == "no":
            print(f"    [Result] Tier 1 FAIL → score=0")
            return {
                "valid": True,
                "score": 0,
                "details": {
                    "optical_flow": of_result,
                    "tier1_coarse": coarse_result,
                    "tier2_fine": "not_run",
                    "reason": "coarse_check_failed",
                },
            }

        # ── Tier 2: Per-frame VLM scoring ──
        print(f"    [Tier 2] Per-frame VLM scoring...")
        fine_result = self._tier2_fine(
            video_path, case_dir, client, model,
            target_object, surface_desc, video_info,
        )
        final_score = fine_result["score_avg"]
        print(f"    [Tier 2] Avg score: {final_score:.2f} "
              f"({fine_result['num_scored']} scored, "
              f"{fine_result['num_invalid']} invalid, "
              f"{fine_result['num_na']} N/A)")

        print(f"    [Result] score={final_score:.2f}")

        return {
            "valid": True,
            "score": final_score,
            "details": {
                "optical_flow": of_result,
                "tier1_coarse": coarse_result,
                "tier2_fine": fine_result,
            },
        }

    def _tier1_coarse(self, video_path, client, model, eval_args,
                      target_object, surface_desc, video_info,
                      tpv=False):
        """Uniform-sample frames and ask VLM about global reflection plausibility."""
        frames_data = extract_frames(video_path, num_frames=12, max_resolution=384)

        question = eval_args.get("coarse_question")
        if not question:
            template = COARSE_TEMPLATE_TPV if tpv else COARSE_TEMPLATE_FPV
            question = template.format(
                target_object=target_object,
                surface_desc=surface_desc,
            )

        messages = build_vlm_message(
            frames_data["frames"], question,
            video_duration=video_info["duration_sec"],
        )
        response = query_vlm(client, model, messages)
        answer = parse_yes_no(response)
        print(f"      VLM answer: {answer}")
        print(f"      Response (first 300 chars): {response[:300]}")
        return {"answer": answer, "question": question, "response": response}

    def _tier2_fine(self, video_path, case_dir, client, model,
                    target_object, surface_desc, video_info):
        """Per-frame VLM scoring with first-frame reference."""
        from decord import VideoReader, cpu

        # Load first frame as reference
        ff_path = os.path.join(case_dir, "first_frame.png")
        ref_img = Image.open(ff_path)
        ref_b64 = _frame_to_base64(np.array(ref_img), max_resolution=512)
        ref_img.close()

        # Sample video frames
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        fps = vr.get_avg_fps()
        num_samples = min(8, total)
        indices = np.linspace(0, total - 1, num_samples, dtype=int).tolist()
        batch = vr.get_batch(indices)
        frames_np = _to_numpy(batch)

        def _score_frame(args):
            idx, frame = args
            timestamp = round(idx / fps, 2)
            frame_b64 = _frame_to_base64(frame, max_resolution=512)
            question = TIER2_SCORING_TEMPLATE.format(
                timestamp=timestamp,
                target_object=target_object,
                surface_desc=surface_desc,
            )
            content = [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}},
                {"type": "text", "text": question},
            ]
            messages = [{"role": "user", "content": content}]
            response = query_vlm(client, model, messages)
            score = _parse_score(response)
            return {
                "frame_idx": idx,
                "timestamp": timestamp,
                "score": score,
                "response": response,
                "question": question,
            }

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_score_frame, zip(indices, frames_np)))

        for r in results:
            score_label = str(r["score"]) if r["score"] is not None else "N/A"
            print(f"      frame {r['frame_idx']} ({r['timestamp']}s): score={score_label}")

        valid_scores = [r["score"] for r in results if r["score"] is not None and r["score"] >= 0]
        num_invalid = sum(1 for r in results if r["score"] is not None and r["score"] < 0)
        num_na = sum(1 for r in results if r["score"] is None)

        if valid_scores:
            score_avg = round(sum(valid_scores) / len(valid_scores) / 2.0, 3)
        else:
            score_avg = 0.0

        return {
            "score_avg": score_avg,
            "per_frame": results,
            "num_scored": len(valid_scores),
            "num_invalid": num_invalid,
            "num_na": num_na,
            "score_sum": sum(valid_scores) if valid_scores else 0,
            "score_max": 2,
        }
