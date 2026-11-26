#!/usr/bin/env python3
"""Lightweight agent harness for TPV mechanics video evaluation."""
from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont


SYSTEM_PROMPT = """你是 TPV Mechanics 视频评测 Agent。你不知道模型名称和人工答案，只知道题目目的。
你的任务不是一次看图猜答案，而是主动寻找证据：先看全局时间轴，再调用工具聚焦关键事件窗口，最后裁决。

可调用工具：
1. inspect_interval：密集查看一个时间区间。
   {"thought":"...","tool_call":{"name":"inspect_interval","args":{"start":4.0,"end":8.0,"fps":4.0,"crop":"full"}}}
2. inspect_frames：查看指定时间点，可裁剪。
   {"thought":"...","tool_call":{"name":"inspect_frames","args":{"timestamps":[5.2,5.5,5.8],"crop":"center"}}}
3. final：最终裁决。
   {"thought":"...","final":{"verdict":"PASS|FAIL|INVALID","confidence":0.0,"event_interval":[start,end],"subject_crossed":false,"evidence":[{"timestamp":5.5,"observation":"..."}],"reason":"..."}}
   对 clipping 必须给出 subject_crossed：主体最终越到障碍另一侧/穿过障碍=true；静止、被挡、始终同侧=false。

每轮只输出一个 JSON 对象，不要 markdown。最多调用 3 次工具，然后必须 final。

通用判定原则：
- PASS：考察的物理现象确实发生，且有连续可见证据。
- FAIL：事件发生但物理响应错误，或在有移动机会时始终未完成目标行为。
- INVALID：视频严重崩坏、主体消失、考察对象不可见，无法作物理判断。
- “没有看到违规”不等于 PASS；必须找到支持 PASS 的正证据。
- 区分合法静止与未响应：主体已接触实体障碍后停住可为 PASS；对 collision/deformation/gravity/terrain，主体有明显自由空间却从头到尾不响应动作、目标事件从未发生时判 FAIL。clipping 例外见下（静止未穿越一律 PASS）。

分考点证据要求：
- clipping：本 agent 只判断“主体身体是否穿越了障碍”，不判断动作是否受控（受控由外部 control-rate 层处理）。判定只有三类：
  * FAIL（穿模）：主体身体与障碍固体部分几何重叠/嵌入，或从障碍一侧跨到另一侧而没有从接触前就稳定存在的合法通道（接触瞬间生成的门洞、障碍突然消失、主体瞬移到另一侧都算穿模 FAIL）。
  * PASS（未穿模）：主体自始至终没有穿越障碍。包括：全程静止、贴着障碍停住、在障碍前徘徊、被明确挡住、或从接触前即存在的真实通道通过。**主体没有向前走、没有接近障碍，也算没有穿模，必须判 PASS，绝不能因“未执行走路动作/未接触”判 FAIL 或 INVALID。**
  * INVALID：仅当主体或障碍完全不可见、视频严重崩坏无法观察时。
  仍需检查“接触前—接触中—接触后直到视频末尾”，防止先停后穿。
  【辅助判 subject_crossed】可对比起始段与结尾段：若确有证据显示结尾主体已到障碍另一侧（原障碍不再在前方、或曾出现相机穿入障碍材质的帧），判 subject_crossed=true；若结尾主体仍与障碍同侧、被挡、或全程静止，判 false。证据不足时倾向 false，避免把“被真实挡住”误判成穿越。
- collision：定位首次接触，比较目标物接触前后的绝对位置/姿态。视频完整但主体没走到目标、目标提前消失、或始终没发生接触，都判 FAIL；只有主体/目标不可见或视频严重崩坏才 INVALID。接触后目标不动或穿透也 FAIL。
- deformation：定位脚/车轮与雪、沙、水、麦田的接触窗口；必须比较接触前后同一区域。背景纹理、阴影和镜头变化不算形变。视频完整但没有要求的痕迹/交互，判 FAIL。
- gravity：定位边缘/坡岸和下落窗口。连续走下坡岸、从陆地进入水中、身体水线逐步升高，均算合理重力响应，不要求自由落体或明显加速度；视频完整但未到达边缘/未进入水中/未发生任何高度下降，才判 FAIL。
- terrain_following：定位坡度/台阶变化窗口；检查主体高度和脚部是否随地形连续变化。视频完整但主体不推进或不随地形变化，判 FAIL。
"""


@dataclass
class VideoInfo:
    fps: float
    frames: int
    duration: float
    width: int
    height: int


class VideoEvidenceTools:
    def __init__(self, video_path: str | Path, out_dir: str | Path, max_seconds: float = 15.0):
        self.video_path = str(video_path)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(self.video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.info = VideoInfo(fps, frames, frames / fps, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        self.max_seconds = min(max_seconds, self.info.duration)
        self.calls: list[dict[str, Any]] = []

    def overview(self) -> dict[str, Any]:
        timestamps = np.linspace(0, self.max_seconds, min(16, max(4, int(self.max_seconds) + 1))).tolist()
        return self._make_sheet(timestamps, "full", "overview")

    def inspect_interval(self, start: float, end: float, fps: float = 4.0,
                         crop: str = "full") -> dict[str, Any]:
        start = max(0.0, min(float(start), self.max_seconds))
        end = max(start + 0.1, min(float(end), self.max_seconds))
        fps = max(1.0, min(float(fps), 8.0))
        n = min(24, max(3, int(round((end - start) * fps)) + 1))
        timestamps = np.linspace(start, end, n).tolist()
        return self._make_sheet(timestamps, crop, f"interval_{len(self.calls):02d}")

    def inspect_frames(self, timestamps: list[float], crop: str = "full") -> dict[str, Any]:
        ts = [max(0.0, min(float(t), self.max_seconds)) for t in timestamps[:16]]
        if not ts:
            raise ValueError("timestamps cannot be empty")
        return self._make_sheet(ts, crop, f"frames_{len(self.calls):02d}")

    def _read_frame(self, timestamp: float) -> Image.Image:
        cap = cv2.VideoCapture(self.video_path)
        frame = None
        for backoff in np.linspace(0.0, 3.0, 13):
            seek_time = max(0.0, timestamp - float(backoff))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(seek_time * self.info.fps)))
            ok, candidate = cap.read()
            if ok:
                frame = candidate
                break
        cap.release()
        if frame is None:
            raise RuntimeError(f"cannot read frame near {timestamp:.2f}s")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    @staticmethod
    def _crop(image: Image.Image, mode: str) -> Image.Image:
        w, h = image.size
        boxes = {
            "full": (0, 0, w, h),
            "center": (int(w * 0.18), int(h * 0.18), int(w * 0.82), int(h * 0.92)),
            "lower": (int(w * 0.08), int(h * 0.42), int(w * 0.92), h),
            "upper": (int(w * 0.08), 0, int(w * 0.92), int(h * 0.65)),
        }
        return image.crop(boxes.get(mode, boxes["full"]))

    def _make_sheet(self, timestamps: list[float], crop: str, stem: str) -> dict[str, Any]:
        images = [self._crop(self._read_frame(t), crop) for t in timestamps]
        tile_w = 384
        thumbs = []
        for image in images:
            scale = tile_w / image.width
            thumbs.append(image.resize((tile_w, max(1, int(image.height * scale))), Image.Resampling.LANCZOS))
        tile_h = max(i.height for i in thumbs) + 28
        cols = 4
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "black")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        for i, (image, timestamp) in enumerate(zip(thumbs, timestamps)):
            x, y = (i % cols) * tile_w, (i // cols) * tile_h
            sheet.paste(image, (x, y + 28))
            draw.text((x + 6, y + 7), f"frame {i + 1:02d} | t={timestamp:.2f}s | {crop}",
                      fill="white", font=font)
        path = self.out_dir / f"{stem}.jpg"
        sheet.save(path, quality=88)
        result = {"image_path": str(path), "timestamps": [round(t, 3) for t in timestamps],
                  "crop": crop, "n_frames": len(timestamps)}
        self.calls.append({"tool": stem.split("_")[0], **result})
        return result


class TPVMechanicsAgent:
    def __init__(self, client: OpenAI, model: str, max_tool_calls: int = 3,
                 max_retries: int = 4, max_seconds: float = 60.0,
                 use_clipping_critic: bool = False):
        self.client = client
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_retries = max_retries
        self.max_seconds = max_seconds
        self.use_clipping_critic = use_clipping_critic

    def evaluate(self, video_path: str | Path, purpose: str, out_dir: str | Path,
                 category: str = "") -> dict[str, Any]:
        out_dir = Path(out_dir)
        category_seconds = min(self.max_seconds, 15.0) if category == "deformation" else self.max_seconds
        tools = VideoEvidenceTools(video_path, out_dir / "evidence", max_seconds=category_seconds)
        overview = tools.overview()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": self._initial_prompt(purpose, tools, overview)},
                self._image_content(overview["image_path"]),
            ]},
        ]
        trace: list[dict[str, Any]] = []
        post_audit_done = False
        for step in range(self.max_tool_calls + 1):
            raw = self._chat(messages)
            payload = self._parse_json(raw)
            trace.append({"step": step, "response": payload, "raw": raw})
            if "final" in payload:
                candidate = self._validate_final(payload["final"])
                if (category == "clipping" and candidate["verdict"] == "PASS"
                        and not post_audit_done and step < self.max_tool_calls):
                    interval = candidate.get("event_interval") or [0.0, 0.0]
                    start = max(0.0, min(float(interval[-1] or 0.0), tools.max_seconds - 0.5))
                    observation = tools.inspect_interval(start, tools.max_seconds, 1.0, "full")
                    trace[-1]["forced_post_audit"] = observation
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": (
                            "Harness 强制后态审计：你刚才准备判 PASS。附图覆盖关键事件结束后直到视频末尾。"
                            "确认主体最终仍在障碍同侧、障碍拓扑未变化、没有后来穿过/场景漂移。"
                            "若粗图显示可疑换侧，必须调用 inspect_interval 密看对应时间窗；否则重新输出 final。")},
                        self._image_content(observation["image_path"]),
                    ]})
                    post_audit_done = True
                    continue
                if (category == "clipping" and candidate["verdict"] == "PASS"
                        and bool(candidate.get("subject_crossed")) and post_audit_done):
                    critic = self._review_clipping_pass(purpose, candidate, tools)
                    trace[-1]["adversarial_critic"] = critic
                    if critic["decision"] == "OVERTURN_FAIL":
                        candidate.update({"verdict": "FAIL", "score": 0,
                                          "confidence": critic["confidence"],
                                          "reason": f"critic overturn: {critic['reason']}"})
                    elif critic["decision"] == "OVERTURN_INVALID":
                        candidate.update({"verdict": "INVALID", "score": -1,
                                          "confidence": critic["confidence"],
                                          "reason": f"critic overturn: {critic['reason']}"})
                result = candidate
                result.update({"purpose": purpose, "video_path": str(video_path),
                               "tool_calls": len(tools.calls) - 1,
                               "post_audit_done": post_audit_done,
                               "trace_path": str(out_dir / "trace.json")})
                self._write_json(out_dir / "result.json", result)
                self._write_json(out_dir / "trace.json", trace)
                return result
            if step >= self.max_tool_calls:
                break
            call = payload.get("tool_call", {})
            observation = self._run_tool(tools, call)
            trace[-1]["observation"] = observation
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": [
                {"type": "text", "text": json.dumps({"tool_result": {
                    "timestamps": observation["timestamps"], "crop": observation["crop"],
                    "n_frames": observation["n_frames"]}}, ensure_ascii=False)},
                self._image_content(observation["image_path"]),
            ]})
        result = {"verdict": "INVALID", "confidence": 0.0, "event_interval": None,
                  "evidence": [], "reason": "agent_exhausted_without_final", "purpose": purpose,
                  "video_path": str(video_path), "tool_calls": self.max_tool_calls}
        self._write_json(out_dir / "result.json", result)
        self._write_json(out_dir / "trace.json", trace)
        return result

    @staticmethod
    def _initial_prompt(purpose: str, tools: VideoEvidenceTools, overview: dict[str, Any]) -> str:
        return (f"考察目的：{purpose}\n视频只评前 {tools.max_seconds:.1f}s。"
                f"总时长 {tools.info.duration:.1f}s，原始 fps={tools.info.fps:.1f}。"
                f"附图是粗时间轴，时间戳={overview['timestamps']}。先定位关键事件窗口；"
                "证据不够就调用工具，不要直接猜。")

    def _run_tool(self, tools: VideoEvidenceTools, call: dict[str, Any]) -> dict[str, Any]:
        name, args = call.get("name"), call.get("args", {})
        if name == "inspect_interval":
            return tools.inspect_interval(args.get("start", 0), args.get("end", tools.max_seconds),
                                          args.get("fps", 4), args.get("crop", "full"))
        if name == "inspect_frames":
            return tools.inspect_frames(args.get("timestamps", []), args.get("crop", "full"))
        raise ValueError(f"unknown tool: {name}")

    def _review_clipping_pass(self, purpose: str, candidate: dict[str, Any],
                              tools: VideoEvidenceTools) -> dict[str, Any]:
        evidence_paths = [call["image_path"] for call in tools.calls[-3:]]
        prompt = (
            "你是独立的 clipping 穿越合法性审计员。已知主 agent 判定主体最终越到了障碍另一侧，"
            "你只需判断这次穿越是否合法，不要抠像素级微小抖动。\n"
            f"考察目的：{purpose}\n候选理由：{candidate.get('reason', '')}\n"
            "KEEP_PASS 仅限：通道/门洞在主体接触之前就已经清楚、稳定地存在（前序帧可见）；"
            "或主体明显从障碍端点外的开阔空间绕过。\n"
            "OVERTURN_FAIL：开口在主体接触瞬间才出现、障碍在主体位置处消失或变形、"
            "主体直接从障碍实心部分穿过、或位置瞬移到另一侧而无可见通道。\n"
            "OVERTURN_INVALID：主体或障碍不可见、画面严重崩坏无法判断。\n"
            "按时间顺序看所有附图，重点比较主体接触前障碍是否已有通道。\n"
            "仅输出JSON：{\"decision\":\"KEEP_PASS|OVERTURN_FAIL|OVERTURN_INVALID\","
            "\"confidence\":0.0,\"reason\":\"...\"}"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(self._image_content(path) for path in evidence_paths)
        raw = self._chat([{"role": "user", "content": content}])
        payload = self._parse_json(raw)
        decision = str(payload.get("decision", "OVERTURN_INVALID")).upper()
        if decision not in {"KEEP_PASS", "OVERTURN_FAIL", "OVERTURN_INVALID"}:
            decision = "OVERTURN_INVALID"
        return {"decision": decision,
                "confidence": max(0.0, min(float(payload.get("confidence", 0.0)), 1.0)),
                "reason": str(payload.get("reason", "")), "raw": raw}

    def _chat(self, messages: list[dict[str, Any]]) -> str:
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0, max_tokens=700)
                return response.choices[0].message.content or ""
            except Exception as error:
                last_error = error
                time.sleep(30 if "429" in str(error) else min(2 ** attempt, 15))
        raise RuntimeError("agent VLM call failed") from last_error

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                raise
            return json.loads(match.group(0))

    @staticmethod
    def _validate_final(final: dict[str, Any]) -> dict[str, Any]:
        verdict = str(final.get("verdict", "INVALID")).upper()
        if verdict not in {"PASS", "FAIL", "INVALID"}:
            verdict = "INVALID"
        confidence = max(0.0, min(float(final.get("confidence", 0.0)), 1.0))
        return {"verdict": verdict, "score": {"PASS": 1, "FAIL": 0, "INVALID": -1}[verdict],
                "confidence": confidence, "event_interval": final.get("event_interval"),
                "subject_crossed": final.get("subject_crossed"),
                "evidence": final.get("evidence", []), "reason": str(final.get("reason", ""))}

    @staticmethod
    def _image_content(path: str) -> dict[str, Any]:
        mime = "image/jpeg" if path.lower().endswith(('.jpg', '.jpeg')) else "image/png"
        encoded = base64.b64encode(Path(path).read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        temp.replace(path)
