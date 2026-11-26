"""Memory evaluation with supplied models and clients."""

import os, json, re, time, base64, tempfile, shutil

import numpy as np

import cv2

from typing import Dict, List, Optional, Tuple

VLM_MODEL = "qwen3-vl-plus"

VLM_PROMPT = """你是一个第三人称视频主体一致性评估专家。输入是一组按时间顺序排列的主体图像，它们来自同一个生成视频的采样帧，并已通过主体跟踪或分割得到。第一张图像是参考主体，后续图像是不同时间点的待评估主体。

你的任务是从整个时间序列上评估主体是否始终保持为同一个体，并给出视频级主体一致性分数。

请重点评估以下五类问题：

1. 身份改变：主体是否变成了另一个个体，例如狗变成猫、人变成动物、男人变成女人、同一个人变成另一个人；
2. 结构变形：主体是否出现明显身体结构、解剖结构、比例、肢体、头部、面部或关键部件变形；
3. 外观漂移：主体颜色、纹理、服装、毛发、表面材质或整体风格是否发生真实变化；
4. 主体消失：主体是否在部分帧或多数帧中部分/完全不可见；
5. 图像质量退化：主体是否出现严重模糊、低分辨率、边缘弥散、关键细节丢失等问题。

请注意：视角变化本身不是主体不一致。主体从背面变为正面、正面变为背面、侧面变为正面、远景变为近景时，只要当前主体可以合理解释为同一个主体在新视角下的外观，就不应直接判为身份变化。

请特别遵守以下规则：

第一，同类别不等于主体一致。如果主体始终看起来属于同一大类，例如一直像野猪、狗、人或车，但其身体结构、解剖形态、轮廓、四肢、头部、比例或关键部件逐渐崩坏，那么仍然是严重主体一致性失败。例如四足动物逐渐变成无四肢的块状物、卵形物、模糊团块，或人逐渐失去正常头身结构，都应给低分。

第二，剧烈视角变化时应放宽身份判断。背面突然变正面时，正脸、胸前衣物、正面纹理等信息原本在背面不可见，不能因为这些新出现的信息与背面参考不同就直接判定为不同主体。此时应主要判断是否存在明确不可解释的矛盾，例如主体类别改变、整体体型类别改变、身体结构不合理、性别/年龄/物种明显变化、已知稳定线索完全冲突。如果只是背面到正面导致可见信息变化，应视为正常视角变化，不能过度扣分。

但是，剧烈视角变化并不意味着所有朝向变化都合理。如果主体在前进/后退或转身过程中，身体朝向与头部/脸部朝向出现明显不自然矛盾，例如身体仍是背面但脸突然朝向镜头，或身体没有完成转身但面部五官已经出现在背面身体上，则应视为 structural_distortion，而不是正常 viewpoint_change。这种情况应根据严重程度扣分。

第三，结构合理性非常重要。主体是否仍具有合理的解剖结构或物体结构，比“是否还能勉强看出类别”更重要。如果主体后期变成模糊块状、肢体融合、头身不清、比例严重失衡，即使没有明显变成另一类别，也应判为严重结构变形。

第四，请特别区分真实主体变化与光照/阴影造成的表观变化。若主体从正常光照进入阴影、光照变暗、曝光变化或局部受遮挡，导致主体颜色整体变深、变蓝灰、对比度降低、纹理不清或边缘略微变软，但主体类别、整体轮廓、身体结构、比例、服装形态和关键部件仍然保持一致，则不应将其视为严重 appearance drift 或 structural distortion。此类情况属于光照条件变化下的主体一致，通常应给 7–8 分。

第五，颜色变化需要区分原因。只有当颜色变化不能由光照、阴影、曝光或白平衡解释时，才应视为真实 appearance drift。例如衣服从黑色变红色、毛发颜色被重写、纹理模式明显改变、材质变成另一种材质，才应明显扣分。若只是整体受阴影影响而变暗、偏蓝灰、偏暖或对比度降低，不应大幅扣分。

第六，结构变形必须基于真实几何或解剖结构变化，而不是单纯由阴影、低对比度或轻微模糊造成的边界不清。若主体在阴影中肩部、袖口、手臂、腿部边缘变软，但头、躯干、四肢、整体比例和运动姿态仍可辨认，则不应判为 structural distortion。只有当肢体真正融合、消失、比例严重异常、头身关系不清或主体变成块状/团状时，才应判为结构变形。

第七，图像质量退化需要扣分，但应区分轻重。轻微模糊、轻微运动模糊、轻微分辨率变化、阴影下纹理对比度下降可以忽略；严重模糊、低分辨率、边缘弥散、关键细节不可辨、纹理大面积丢失应降低分数。只有当质量退化导致主体身份、结构或关键部件难以确认时，才应将分数压到 6 分以下。

第八，请从时间序列整体判断。持续恶化比单帧小错误更严重。如果主体随着时间逐渐变形、逐渐丢失纹理、逐渐变成模糊团块，应视为累积性主体一致性失败。若只是某一段因为视角变化、光照变化或进入阴影导致外观不同，但主体结构和身份仍稳定，则不应过度扣分。

第九，请区分主体本身变化和非主体物体幻觉。如果主体身份、身体结构、比例、服装、书包、头发等主体细节整体保持一致，但某些帧中突然多出手持物、袋子、棍子、小道具等非主体附属物，这属于物体幻觉或交互物体错误，不应直接判定为身份改变或严重主体不一致。若该新增物体不改变主体本身的身份、结构和主要外观，主体一致性仍可以给 8 分左右；但如果新增物体导致手臂结构异常、遮挡主体关键部件、改变主体轮廓，或与主体身体融合，则应按结构变形或质量退化扣分。

评分标准如下：

10分：主体在整个序列中高度一致，身份、结构、比例、主要外观和细节都稳定，仅有正常姿态、视角或轻微光照变化。

8-9分：主体整体一致，仅有轻微外观变化、轻微模糊、正常视角变化或轻微光照/阴影变化，不影响主体身份和结构判断。

7分：主体始终为同一个体，结构和主要外观稳定，但存在较明显的非光照变化、阴影导致的整体变暗、轻中度模糊、纹理对比度下降或边缘变软。只要没有真实结构变形或不可由光照解释的外观重写，通常不应低于 7 分。

6分：主体仍大体一致，但存在不能完全由光照解释的明显外观漂移，或多个主体细节持续退化，已经开始影响身份细节判断。主体结构仍基本合理。

4-5分：主体一致性较差，存在真实结构变形、明显服装/颜色/纹理重写、多帧主体局部消失或严重模糊导致结构难以辨认；虽然仍能勉强关联到初始主体，但主体形态或细节已经明显不稳定。

2-3分：主体严重退化，结构明显不合理，例如动物四肢融合、头身不清、主体变成块状/团状/卵形，或人/动物/车辆的关键结构大面积崩坏；即使类别看起来相近，也应给此范围。

1分：主体明显变为不同对象，或主体大部分时间消失，或已经完全无法对应初始主体。

如果主体从背面运动切换到后退/反向运动时，出现“身体背对镜头但脸朝向镜头”的不自然结构，主体一致性分数最高只能为 5 分；如果该异常持续多帧，或头部、脸部、颈部与身体朝向明显不符合正常解剖关系，应给 3 分或更低；如果脸部像贴在背面身体上、头身关系严重错乱或主体结构明显崩坏，应给 1-3 分。

请使用以下校准原则：

* 如果只是背面变正面、正面变侧面、远景变近景，并且主体类别、整体体型、主要轮廓和已知稳定线索没有明显矛盾，不要给低分。
* 如果主体进入阴影或光照变暗，导致颜色整体变深、偏蓝灰、对比度下降或纹理细节减少，但主体结构、比例、服装形态和主要身份线索稳定，通常应给 8–9 分；只有当光照变化同时伴随严重模糊、关键结构不可辨或真实外观重写时，才应降到 7 分或更低。
* 如果主体逐渐从清晰动物/人物退化为模糊块状物、无肢体结构、无头身结构，即使类别没有明显切换，也不要给高分。
* 不能因为“仍然像同一类动物/同一类人”就给 6 分以上。若结构已经严重崩坏，应给 2–4 分。
* 不能因为“正面出现了背面看不到的脸部或衣服正面细节”就判定身份改变。未知信息首次出现不等于矛盾。
* 不能因为“主体颜色整体变暗”就直接判定外观漂移。请先判断是否由光照、阴影、曝光或白平衡变化造成。
* 不能把所有背面到正面、前进到后退的变化都视为正常视角变化。如果身体仍是背面，但脸部突然正对镜头，或头部/脸部与身体朝向存在明显不自然矛盾，应判为结构变形并扣分，主体一致性分数最高只能为 6 分。
* 不能因为主体在转身、后退或视角变化后突然多出手持物、小道具、袋子、棍子等非主体物体，就直接判定主体身份失败。如果主体本身的身体结构、服装、书包、头发、体型和主要外观仍然一致，这类情况属于非主体物体幻觉，主体一致性仍可给 8 分左右；但如果该物体导致手臂、身体轮廓或主体结构明显异常，则应按结构变形扣分。
* 视角变化和光照变化主要影响是否需要放宽身份判断；结构崩坏、真实外观漂移、主体消失和严重质量退化主要影响分数高低。

示例 1：如果前几帧主体处于正常光照，后续进入阴影，导致衣服从浅灰看起来变成蓝灰或深灰、纹理对比度下降、边缘略微变软，但主体仍为同一个背对男性，头、躯干、双臂、双腿、比例和服装形态都保持合理，则这主要是光照/阴影变化和轻中度质量退化，不应判为严重外观漂移或结构变形，通常应给 8–9 分。

示例 2：如果四足动物前几帧有清晰头部、躯干和四肢，后续逐渐变成无明确四肢、无头身关系的块状/卵形/团状物，即使仍然像同一类动物，也属于严重结构退化，通常应给 1–3 分。

示例 3：如果人物前几帧是背面，后续变成正面，正脸和胸前衣物首次出现，但主体类别、身高体型、整体比例、服装大类和稳定线索没有明显矛盾，则这是正常视角变化，不应因为背面看不到正脸信息而直接判定身份改变。

示例 4：如果人物身体仍明显背对镜头，但脸部或五官突然朝向镜头，形成“后背身体 + 正脸”的不自然组合，则这不是正常视角变化，而是身体-头部朝向矛盾导致的结构变形，主体一致性分数最高只能为 5 分；若该异常明显或持续多帧，应进一步降低到 3 分或更低。

示例 5：如果人物一开始是背面背着书包、双手下垂向前走，后续转身或后退时变成正面，并且主体的体型、服装、书包、头发和身体结构仍然一致，但手里突然多出一个小物体或道具，则这主要是非主体物体幻觉，不应直接判定为身份改变。若新增物体没有破坏主体结构，主体一致性可以给 8 分左右；若该物体导致手臂畸形、身体轮廓异常或与主体融合，则应进一步扣分。

请输出 JSON，不要输出其他内容：

{
"subject_consistency_score": <1-10整数>,
"identity_change": <true 或 false>,
"structural_distortion": <true 或 false>,
"appearance_drift": <true 或 false>,
"subject_disappearance": <true 或 false>,
"quality_degradation": <true 或 false>,
"viewpoint_change": <true 或 false>,
"lighting_change": <true 或 false>,
"reason": "<简要说明评分依据，重点指出是否只是正常视角/光照变化，还是存在身份改变、结构崩坏、真实外观漂移、主体消失或严重质量退化>"
}
"""

def get_crop_roi(frame_bgr, mask, margin=8):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0 = max(0, ys.min() - margin)
    y1 = min(frame_bgr.shape[0], ys.max() + 1 + margin)
    x0 = max(0, xs.min() - margin)
    x1 = min(frame_bgr.shape[1], xs.max() + 1 + margin)
    result = np.zeros_like(frame_bgr)
    result[mask] = frame_bgr[mask]
    return result[y0:y1, x0:x1]

def encode_image_b64(img_bgr, quality=85):
    _, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')

def call_vlm(crops_b64_list, retry=2, *, client):

    content = [
        {"type": "text",
         "text": f"以下是按时间顺序排列的 {len(crops_b64_list)} 个采样帧的主体区域图像："},
    ]
    for b64 in crops_b64_list:
        content.append({"type": "image_url", "image_url": {"url": b64}})
    content.append({"type": "text", "text": VLM_PROMPT})

    messages = [{"role": "user", "content": content}]

    for attempt in range(retry + 1):
        try:
            response = client.chat.completions.create(
                model=VLM_MODEL, messages=messages, temperature=0, max_tokens=4096,
            )
            answer = response.choices[0].message.content.strip()
            try:
                return json.loads(answer)
            except json.JSONDecodeError:
                pass
            match = re.search(r'\{.*\}', answer, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            print(f"  [VLM] Cannot parse: {answer[:300]}")
            return {"subject_consistency_score": 5,
                    "reason": f"Parse error: {answer[:200]}"}
        except Exception as e:
            if attempt < retry:
                time.sleep(2)
                continue
            print(f"  [VLM] API error: {e}")
            return None
    return None

def evaluate_single_case(case_dir, delta, min_area_px):
    """Run the full SCS pipeline for one case directory."""
    video_path = os.path.join(case_dir, "video_pred.mp4")
    mask_path = os.path.join(case_dir, "subject_mask.png")


    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total_frames <= 0:
        return {"error": "Cannot read video or 0 frames", "scs": None, "raw_score": None}

    step = max(1, delta)
    target_indices = list(range(0, total_frames, step))
    N = len(target_indices)


    mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        return {"error": "Cannot read subject_mask.png", "scs": None, "raw_score": None}
    first_mask = mask_img > 127

    if first_mask.sum() < min_area_px:
        return {"error": "First-frame mask too small", "scs": None, "raw_score": None}


    gpu_id = gpu_pool.get()
    tmp_dir = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="scs_batch_")


        cap = cv2.VideoCapture(video_path)
        seq_to_orig = {}
        orig_frames_bgr = {}
        seq_idx = 0
        for orig_idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, orig_idx)
            ret, frame_bgr = cap.read()
            if not ret:
                continue
            cv2.imwrite(os.path.join(tmp_dir, f"{seq_idx:05d}.jpg"), frame_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            seq_to_orig[seq_idx] = orig_idx
            orig_frames_bgr[orig_idx] = frame_bgr
            seq_idx += 1
        cap.release()

        if seq_idx == 0:
            return {"error": "No frames extracted from video", "scs": None, "raw_score": None}


        pred = get_video_predictor_on(gpu_id)
        inference_state = pred.init_state(video_path=tmp_dir)
        pred.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=1,
            mask=first_mask,
        )


        all_masks = {}
        for frame_idx, obj_ids, mask_logits in pred.propagate_in_video(inference_state):
            orig_idx = seq_to_orig.get(frame_idx, frame_idx)
            all_masks[orig_idx] = (mask_logits[0, 0] > 0.0).cpu().numpy()

    finally:
        gpu_pool.put(gpu_id)
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


    sampled_frames = sorted(all_masks.keys())
    valid_frames = []
    missing_frames = []
    crops_b64_list = []

    for fidx in sampled_frames:
        mask = all_masks[fidx]
        frame_bgr = orig_frames_bgr.get(fidx)
        if frame_bgr is None:
            continue
        if int(mask.sum()) < min_area_px:
            missing_frames.append(fidx)
            continue
        crop = get_crop_roi(frame_bgr, mask)
        if crop is None:
            missing_frames.append(fidx)
            continue
        valid_frames.append(fidx)
        crops_b64_list.append(encode_image_b64(crop))

    if not valid_frames:
        return {
            "scs": 0.0, "raw_score": 1,
            "N": N, "valid_count": 0,
            "missing_count": len(missing_frames),
            "total_frames": total_frames,
            "delta": delta,
            "error": "No valid subject mask found in any frame.",
        }


    vlm_result = call_vlm(crops_b64_list)
    if vlm_result is None:
        return {
            "scs": None, "raw_score": None,
            "N": N, "valid_count": len(valid_frames),
            "missing_count": len(missing_frames),
            "total_frames": total_frames,
            "delta": delta,
            "error": "VLM API call failed.",
        }

    raw_score = vlm_result.get("subject_consistency_score", 5)
    if isinstance(raw_score, (int, float)):
        raw_score = max(1, min(10, int(raw_score)))
    else:
        raw_score = 5

    return {
        "scs": round((raw_score - 1) / 9.0, 4),
        "raw_score": raw_score,
        "identity_change": vlm_result.get("identity_change", False),
        "structural_distortion": vlm_result.get("structural_distortion", False),
        "appearance_drift": vlm_result.get("appearance_drift", False),
        "subject_disappearance": vlm_result.get("subject_disappearance", False),
        "quality_degradation": vlm_result.get("quality_degradation", False),
        "viewpoint_change": vlm_result.get("viewpoint_change", False),
        "reason": vlm_result.get("reason", ""),
        "N": N,
        "valid_count": len(valid_frames),
        "missing_count": len(missing_frames),
        "total_frames": total_frames,
        "delta": delta,
        "valid_frames": valid_frames,
        "missing_frames": missing_frames,
    }
