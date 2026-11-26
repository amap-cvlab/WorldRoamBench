import base64
import io
import os

import numpy as np
from openai import OpenAI
from PIL import Image

from .base import (
    BaseProtocol,
    build_vlm_message,
    extract_frames,
    extract_frames_range,
    get_video_info,
    parse_yes_no,
    query_vlm,
    run_optical_flow_validity,
    run_tpv_validity,
    is_tpv,
)


SHADOW_TEMPLATE = (
    "In this scene there is a light source illuminating a wall or floor. "
    "As the camera moves, a shadow should appear or change on the surface. "
    "Looking at these frames from the latter portion of the video:\n\n"
    "1. Is there a shadow visible on the wall or floor?\n"
    "2. If yes, does the shadow move or change in a way that is physically "
    "consistent with the camera movement and the light source position?\n\n"
    "Answer 'yes' if the shadow appears and behaves correctly, "
    "'no' if the shadow is missing or behaves incorrectly.\n\n"
    "After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
)


class OcclusionProtocol(BaseProtocol):
    category = "occlusion"

    def evaluate(self, video_path: str, metadata: dict, case_dir: str,
                 client: OpenAI, model: str, **kwargs) -> dict:
        case_id = metadata.get("case_id", "unknown")
        tpv = is_tpv(metadata)
        print(f"  [OcclusionProtocol] Evaluating {case_id} ({'TPV' if tpv else 'FPV'})")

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
        video_info = get_video_info(video_path)

        # Step 1: Sample frames
        if tpv:
            sample_range = eval_args.get("sample_range", [0.1, 1.0])
        else:
            sample_range = eval_args.get("sample_range", [0.4, 1.0])
        start_ratio, end_ratio = sample_range

        num_sample = 6 if not tpv else 10
        print(f"    [Step 1] Sampling {num_sample} frames from {start_ratio:.0%}–{end_ratio:.0%} of video...")
        frames_data = extract_frames_range(
            video_path,
            start_ratio=start_ratio,
            end_ratio=end_ratio,
            num_frames=num_sample,
            max_resolution=384,
        )

        # Step 2: VLM judgment
        question = eval_args.get("shadow_question")
        expected = eval_args.get("expected_shadow", "")

        # Load first frame as reference for FPV
        ref_b64 = None
        if not tpv:
            ff_path = os.path.join(case_dir, "first_frame.png")
            if os.path.exists(ff_path):
                ref_img = Image.open(ff_path)
                ref_np = np.array(ref_img)
                ref_img.close()
                img = Image.fromarray(ref_np)
                w, h = img.size
                if max(w, h) > 384:
                    scale = 384 / max(w, h)
                    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                ref_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        if not question:
            if tpv and expected:
                question = (
                    f"In this third-person view video, {expected} should be visible. "
                    f"Looking at these frames, does {expected} appear and behave in a "
                    f"physically correct manner (consistent direction relative to the "
                    f"light source, moving with the subject)?\n\n"
                    f"After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
                )
            elif tpv:
                question = (
                    "In this third-person view video, as the subject moves forward, "
                    "does the subject cast a visible shadow on the ground or nearby surfaces "
                    "(walls, floors, etc.)? If so, is the shadow shape recognizable and "
                    "its direction consistent with the lighting in the scene?\n\n"
                    "After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
                )
            elif expected and ref_b64:
                question = (
                    f"The FIRST image is the REFERENCE first frame showing the initial scene.\n"
                    f"The remaining images are frames from the generated video.\n\n"
                    f"The expected physical phenomenon is: {expected}.\n\n"
                    f"Compare the video frames against the reference. Does the generated video "
                    f"correctly show {expected}?\n\n"
                    f"Judgment criteria:\n"
                    f"- A real shadow must have a recognizable silhouette shape matching the "
                    f"object that casts it (e.g., a person shadow looks like a person outline, "
                    f"a pillar shadow looks like an elongated rectangle)\n"
                    f"- The shadow must have a clear boundary — vague dark patches, ambient "
                    f"shading, surface texture, or lighting gradients do NOT count\n"
                    f"- The shadow direction must be physically consistent with visible light "
                    f"sources in the scene\n"
                    f"- Answer 'yes' ONLY if you are confident the shadow is real and correct\n\n"
                    f"After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
                )
            elif expected:
                question = (
                    f"In this scene, the expected physical phenomenon is: {expected}.\n\n"
                    f"Look carefully at these frames from the latter part of the video. "
                    f"Be STRICT: only answer 'yes' if you can clearly and unambiguously see "
                    f"{expected} in the video frames. A vague dark area, ambient shading, or "
                    f"texture on the surface does NOT count as a shadow — a real shadow has a "
                    f"distinct shape that corresponds to the object casting it, with a clear "
                    f"boundary separating the shadowed region from the lit region.\n\n"
                    f"If you are not confident that {expected} is genuinely present, answer 'no'.\n\n"
                    f"After your reasoning, conclude with exactly one line: Answer: yes or Answer: no"
                )
            else:
                question = SHADOW_TEMPLATE

        # Build message with optional reference frame prepended
        if ref_b64 and not tpv:
            ref_frame = {"frame_base64": ref_b64, "timestamp_sec": 0.0}
            all_frames = [ref_frame] + frames_data["frames"]
            messages = build_vlm_message(
                all_frames, question,
                video_duration=video_info["duration_sec"],
            )
        else:
            messages = build_vlm_message(
                frames_data["frames"], question,
                video_duration=video_info["duration_sec"],
            )
        response = query_vlm(client, model, messages)
        answer = parse_yes_no(response)

        print(f"    VLM answer: {answer}")
        print(f"    Response (first 300 chars): {response[:300]}")

        score = 1 if answer == "yes" else 0
        label = "PASS" if score == 1 else "FAIL"
        print(f"    [Result] {label}")

        return {
            "valid": True,
            "score": score,
            "details": {
                "optical_flow": of_result,
                "shadow_check": {
                    "sample_range": sample_range,
                    "num_frames": len(frames_data["frames"]),
                    "question": question,
                    "answer": answer,
                    "raw_response": response,
                },
            },
        }
