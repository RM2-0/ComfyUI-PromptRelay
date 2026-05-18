import logging
import re
import json

from comfy_api.latest import io

from .prompt_relay import (
    get_raw_tokenizer,
    map_token_indices,
    build_segments,
    create_mask_fn,
    distribute_segment_lengths,
)

from .patches import detect_model_type, apply_patches
from .advanced_options import PromptRelayAdvancedOptions, RelayOptions

log = logging.getLogger(__name__)

# 无任何有效 prompt 时的兜底文案（须非空，以满足下游 encode 要求）
_DEFAULT_FALLBACK_PROMPT = "default prompt"


def _minimal_prompt_fallback(global_prompt: str = "", epsilon: float = 1e-3) -> tuple[str, str, str, float]:
    """无有效 segment 时统一兜底：优先 global_prompt，否则默认 prompt。永不抛异常。"""
    gp = ""
    if global_prompt is not None:
        try:
            gp = global_prompt.strip() if isinstance(global_prompt, str) else str(global_prompt).strip()
        except Exception:
            gp = ""

    if gp:
        log.warning("[PromptRelayEncodeInput] No valid segments; using global_prompt as single segment")
        return gp, gp, "", epsilon

    log.warning("[PromptRelayEncodeInput] No valid prompts; using default fallback")
    return _DEFAULT_FALLBACK_PROMPT, _DEFAULT_FALLBACK_PROMPT, "", epsilon


def _looks_like_json_payload(text: str) -> bool:
    """判断文本是否更像 JSON 配置而非纯文本 prompt 列表"""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _try_repair_json(stripped)
        stripped = stripped.strip()
    if stripped.startswith(("{", "[")):
        return True
    lower = stripped.lower()
    return '"segments"' in lower or '"global_prompt"' in lower or "'segments'" in lower


def _close_unclosed_brackets(s: str, max_closings: int = 10) -> str:
    """按栈顺序补全未闭合的 [ 和 {（忽略字符串内的括号）"""
    stack: list[str] = []
    in_string = False
    escape = False
    for c in s:
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            stack.append("{")
        elif c == "[":
            stack.append("[")
        elif c == "}":
            if stack and stack[-1] == "{":
                stack.pop()
        elif c == "]":
            if stack and stack[-1] == "[":
                stack.pop()

    if not stack or len(stack) > max_closings:
        return s

    closing = "".join("]" if opener == "[" else "}" for opener in reversed(stack))
    return s.rstrip() + closing


def _sanitize_input(text) -> str:
    """清理输入，确保是有效的字符串"""
    # 处理 None
    if text is None:
        return ""
    
    # 确保是字符串
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return ""
    
    # 移除 BOM 字符 (UTF-8 BOM: \ufeff)
    if text.startswith('\ufeff'):
        text = text[1:]
    
    # 移除 NUL 字符和其他可能导致问题的控制字符 (保留换行和制表符)
    text = ''.join(c for c in text if c >= ' ' or c in '\n\r\t')
    
    return text


def _try_repair_json(text: str) -> str:
    """尝试修复常见的 LLM 生成的 JSON 格式问题"""
    if not text:
        return text
    
    s = text.strip()
    
    # 1. 移除 markdown 代码块包裹 (```json ... ``` 或 ``` ... ```)
    if s.startswith("```"):
        lines = s.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]  # 移除开头的 ```json 或 ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]  # 移除结尾的 ```
        s = "\n".join(lines).strip()
    
    # 2. 按栈顺序补全截断的括号（内层先于外层）
    s = _close_unclosed_brackets(s)
    
    # 3. 移除尾随逗号 (trailing commas): {"a": 1,} -> {"a": 1}
    #    在补全括号之后执行，这样 ],} 会被正确处理为 ]}
    try:
        s = re.sub(r',(\s*[}\]])', r'\1', s)
    except re.error:
        pass  # 正则表达式错误时保持原样
    
    # 4. 处理单引号 -> 双引号 (某些 LLM 可能用单引号)
    # 这个比较危险，只在字符串值外部替换
    # 简单策略: 如果整体没有双引号但有单引号，尝试替换
    if '"' not in s and "'" in s:
        s = s.replace("'", '"')
    
    return s


def _parse_text_fallback(text: str) -> tuple[str, list[str], list[int]]:
    """
    从纯文本提取 global_prompt 和 local_prompts (兜底解析)
    
    此函数设计为永不抛出异常，即使遇到意外输入也会返回合理的默认值。
    
    Returns:
        (global_prompt, list_of_segment_prompts, list_of_segment_lengths)
        lengths 可能为空列表，表示需要自动平均分配
    """
    # 输入验证
    if not text or not isinstance(text, str):
        return "", [], []
    
    text = text.strip()
    if not text:
        return "", [], []
    
    # 形如 JSON 的内容不走多行拆分，避免把未修复的 JSON 拆成多条 segment
    if _looks_like_json_payload(text):
        return "", [], []
    
    # 限制文本长度防止处理超大输入 (1MB)
    max_length = 1024 * 1024
    if len(text) > max_length:
        log.warning("[PromptRelayEncodeInput] Text too long (%d chars), truncating to %d", len(text), max_length)
        text = text[:max_length]
    
    try:
        # 策略 1: 检测 "|" 分隔符 (与现有格式兼容)
        if "|" in text:
            parts = [p.strip() for p in text.split("|") if p.strip()]
            if len(parts) >= 1:
                # 过滤空白段落
                parts = [p for p in parts if p]
                if parts:
                    log.info("[PromptRelayEncodeInput] Fallback: detected pipe-separated format with %d segments", len(parts))
                    return parts[0], parts, []
        
        # 策略 2: 检测数字编号列表 (1. xxx, 2. xxx 或 1) xxx, 2) xxx)
        try:
            numbered_pattern = re.compile(r'^\s*(\d+)[.\)]\s*(.+)$', re.MULTILINE)
            numbered_matches = numbered_pattern.findall(text)
            if len(numbered_matches) >= 2:
                segments = [m[1].strip() for m in numbered_matches if m[1].strip()]
                if segments:
                    log.info("[PromptRelayEncodeInput] Fallback: detected numbered list with %d segments", len(segments))
                    # 尝试从文本开头提取 global_prompt (编号列表之前的内容)
                    first_num_pos = text.find(numbered_matches[0][0] + ".")
                    if first_num_pos < 0:
                        first_num_pos = text.find(numbered_matches[0][0] + ")")
                    global_part = text[:first_num_pos].strip() if first_num_pos > 0 else segments[0]
                    return global_part, segments, []
        except re.error as e:
            log.warning("[PromptRelayEncodeInput] Regex error in numbered list detection: %s", e)
        
        # 策略 3: 按换行符分割的多行文本
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if len(lines) >= 2:
            # 检测是否有 "global:" 或 "global_prompt:" 等关键词
            global_prompt = ""
            segments = []
            
            for line in lines:
                if not line:
                    continue
                lower_line = line.lower()
                if lower_line.startswith("global:") or lower_line.startswith("global_prompt:"):
                    parts = line.split(":", 1)
                    if len(parts) > 1:
                        global_prompt = parts[1].strip()
                elif lower_line.startswith("segment") and ":" in line:
                    # segment 1: xxx 或 segment: xxx
                    parts = line.split(":", 1)
                    if len(parts) > 1 and parts[1].strip():
                        segments.append(parts[1].strip())
                elif lower_line.startswith("prompt") and ":" in line:
                    # prompt: xxx 或 prompt 1: xxx
                    parts = line.split(":", 1)
                    if len(parts) > 1 and parts[1].strip():
                        segments.append(parts[1].strip())
                else:
                    # 普通行，作为 segment
                    segments.append(line)
            
            # 过滤空白段落
            segments = [s for s in segments if s]
            
            if segments:
                if not global_prompt:
                    global_prompt = segments[0]
                log.info("[PromptRelayEncodeInput] Fallback: detected multi-line format with %d segments", len(segments))
                return global_prompt, segments, []
        
        # 策略 4: 单行文本，作为单一 segment
        log.info("[PromptRelayEncodeInput] Fallback: using entire text as single segment")
        return text, [text], []
        
    except Exception as e:
        # 捕获所有异常，返回最基本的兜底结果
        log.error("[PromptRelayEncodeInput] Unexpected error in text fallback: %s", e)
        return text, [text], []


def _parse_prompt_config(prompt_config) -> tuple[str, str, str, float]:
    """
    多层解析 prompt_config，返回 (global_prompt, local_prompts, segment_lengths, epsilon)
    
    解析优先级:
    1. 标准 JSON 解析
    2. JSON 修复后解析
    3. 文本解析兜底
    4. 单一 prompt 兜底
    
    此函数设计为永不抛出异常，确保始终能返回可用于 encode 的结果。
    """
    # 输入清理和验证
    text = _sanitize_input(prompt_config)
    
    if not text or not text.strip():
        log.warning("[PromptRelayEncodeInput] prompt_config is empty; using default fallback")
        return _minimal_prompt_fallback()
    
    text = text.strip()
    epsilon = 1e-3
    
    # ========== 第 1 层: 标准 JSON 解析 ==========
    try:
        data = json.loads(text)
        log.info("[PromptRelayEncodeInput] Successfully parsed as standard JSON")
        return _extract_from_json(data, epsilon)
    except json.JSONDecodeError as e:
        log.warning("[PromptRelayEncodeInput] Standard JSON parse failed: %s, trying repair...", e)
    except Exception as e:
        log.warning("[PromptRelayEncodeInput] Standard JSON extraction failed: %s, trying repair...", e)
    
    # ========== 第 2 层: JSON 修复后解析 ==========
    try:
        repaired = _try_repair_json(text)
        if repaired != text:
            log.info("[PromptRelayEncodeInput] Attempting to parse repaired JSON...")
        data = json.loads(repaired)
        log.info("[PromptRelayEncodeInput] Successfully parsed repaired JSON")
        return _extract_from_json(data, epsilon)
    except json.JSONDecodeError as e:
        log.warning("[PromptRelayEncodeInput] Repaired JSON parse failed: %s, trying text fallback...", e)
    except Exception as e:
        log.warning("[PromptRelayEncodeInput] Repaired JSON extraction failed: %s, trying text fallback...", e)
    
    # ========== 第 3 层: 文本解析兜底 ==========
    try:
        global_prompt, segment_prompts, segment_lens = _parse_text_fallback(text)
        
        if segment_prompts:
            local_prompts = " | ".join(segment_prompts)
            segment_lengths = ", ".join(str(l) for l in segment_lens) if segment_lens else ""
            log.info("[PromptRelayEncodeInput] Text fallback successful: global='%s...', %d segments",
                     global_prompt[:50] if len(global_prompt) > 50 else global_prompt, 
                     len(segment_prompts))
            return global_prompt, local_prompts, segment_lengths, epsilon
    except Exception as e:
        log.warning("[PromptRelayEncodeInput] Text fallback failed: %s, using ultimate fallback...", e)
    
    # ========== 第 4 层: 终极兜底 - 将整个文本作为单一 segment ==========
    log.warning("[PromptRelayEncodeInput] All parsing failed, using entire text as single segment")
    if text.strip():
        return text, text, "", epsilon
    return _minimal_prompt_fallback()


def _extract_from_json(data, default_epsilon: float) -> tuple[str, str, str, float]:
    """从解析后的 JSON 数据提取字段，具有完整的类型检查和边界处理"""
    epsilon = default_epsilon
    
    # 确保 data 是字典
    if not isinstance(data, dict):
        # 如果是列表，尝试将其作为 segments
        if isinstance(data, list):
            data = {"segments": data}
        else:
            log.warning("[PromptRelayEncodeInput] Unexpected JSON root type %s; using fallback", type(data).__name__)
            return _minimal_prompt_fallback(epsilon=epsilon)
    
    # 提取 global_prompt
    global_prompt = data.get("global_prompt", "")
    if not isinstance(global_prompt, str):
        try:
            global_prompt = str(global_prompt) if global_prompt is not None else ""
        except Exception:
            global_prompt = ""
    
    # 提取 epsilon (带边界检查)
    if "epsilon" in data:
        try:
            eps_val = data["epsilon"]
            if isinstance(eps_val, str):
                eps_val = float(eps_val)
            if isinstance(eps_val, (int, float)) and 1e-6 <= eps_val <= 0.99:
                epsilon = float(eps_val)
        except (ValueError, TypeError):
            pass  # 保持默认值
    
    # 提取 segments
    segments = data.get("segments", [])
    if not isinstance(segments, list):
        # 尝试转换
        if segments is None:
            segments = []
        elif isinstance(segments, str):
            # 可能是 JSON 字符串
            try:
                segments = json.loads(segments)
                if not isinstance(segments, list):
                    segments = []
            except (json.JSONDecodeError, TypeError):
                segments = []
        else:
            segments = []
    
    if segments:
        prompts = []
        lengths = []
        for i, seg in enumerate(segments):
            prompt = ""
            length = 0
            
            if seg is None:
                continue
            elif isinstance(seg, dict):
                prompt = seg.get("prompt", "") or seg.get("text", "") or ""
                length = seg.get("length", 0) or seg.get("frames", 0) or 0
            elif isinstance(seg, str):
                # 兼容简化格式: segments 是字符串数组
                prompt = seg
                length = 0
            elif isinstance(seg, (list, tuple)) and len(seg) >= 1:
                # 兼容元组格式: [prompt, length]
                prompt = str(seg[0]) if seg[0] else ""
                length = seg[1] if len(seg) > 1 else 0
            else:
                log.warning("[PromptRelayEncodeInput] Skipping invalid segment at index %d: %s", i, type(seg))
                continue
            
            # 确保 prompt 是字符串
            if not isinstance(prompt, str):
                try:
                    prompt = str(prompt) if prompt is not None else ""
                except Exception:
                    prompt = ""
            
            # 跳过完全空的 prompt (只有空白字符也算空)
            if not prompt.strip():
                log.warning("[PromptRelayEncodeInput] Skipping empty prompt at index %d", i)
                continue
            
            prompts.append(prompt)
            
            # 处理 length，确保是非负整数
            try:
                if isinstance(length, str):
                    length = float(length)
                length = max(0, int(length))  # 确保非负
                # 限制最大值防止异常
                length = min(length, 100000)
            except (ValueError, TypeError):
                length = 0
            lengths.append(str(length))
        
        if prompts:
            local_prompts = " | ".join(prompts)
            # 如果所有 length 都是 0，则留空让系统自动分配
            if all(l == "0" for l in lengths):
                segment_lengths = ""
            else:
                segment_lengths = ", ".join(lengths)
            
            return global_prompt, local_prompts, segment_lengths, epsilon
    
    # 没有 segments，检查是否有其他可用字段
    # 兼容旧格式: local_prompts 和 segment_lengths 直接作为字段
    if "local_prompts" in data:
        local_prompts = data.get("local_prompts", "")
        segment_lengths = data.get("segment_lengths", "")
        if not isinstance(local_prompts, str):
            try:
                local_prompts = str(local_prompts) if local_prompts is not None else ""
            except Exception:
                local_prompts = ""
        if not isinstance(segment_lengths, str):
            try:
                segment_lengths = str(segment_lengths) if segment_lengths is not None else ""
            except Exception:
                segment_lengths = ""
        if local_prompts.strip():
            return global_prompt, local_prompts, segment_lengths, epsilon
    
    # 没有有效 segment：用 global_prompt 或默认 prompt 兜底
    return _minimal_prompt_fallback(global_prompt, epsilon)


def _convert_to_latent_lengths(pixel_lengths, temporal_stride, latent_frames):
    """Convert pixel-space segment lengths to integer latent-space lengths using the
    largest-remainder method. Targets the full `latent_frames` when the pixel sum looks
    like full coverage (within one stride of latent_frames * stride). Otherwise targets
    round(total_pixel / temporal_stride) so partial-coverage timelines stay partial.
    """
    if not pixel_lengths:
        return []
    total_pixel = sum(pixel_lengths)
    if total_pixel <= 0:
        return [1] * len(pixel_lengths)

    naive_total = max(1, round(total_pixel / temporal_stride))
    target_total = min(latent_frames, naive_total)
    # Within one frame of full → user clearly intended full coverage; pin to latent_frames.
    if target_total >= latent_frames - 1:
        target_total = latent_frames

    exact = [p * target_total / total_pixel for p in pixel_lengths]
    result = [int(e) for e in exact]
    diff = target_total - sum(result)
    if diff > 0:
        order = sorted(range(len(exact)), key=lambda i: -(exact[i] - int(exact[i])))
        for k in range(diff):
            result[order[k % len(order)]] += 1

    # Ensure every segment has ≥ 1 latent frame (steal from the largest if needed).
    for i in range(len(result)):
        if result[i] < 1:
            max_idx = max(range(len(result)), key=lambda j: result[j])
            if result[max_idx] > 1:
                result[max_idx] -= 1
                result[i] = 1

    return result


def _encode_relay(model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon, relay_options=None):
    for name, val in (("global_prompt", global_prompt),
                      ("local_prompts", local_prompts),
                      ("segment_lengths", segment_lengths)):
        if val is None:
            raise ValueError(
                f"PromptRelay: '{name}' arrived as None. "
                "Likely causes: a stale workflow JSON saved with null, the timeline "
                "editor's web extension failing to load, or an upstream node returning None. "
                "Set the field to an empty string or fix the upstream connection."
            )

    locals_list = [p.strip() for p in local_prompts.split("|") if p.strip()]
    if not locals_list:
        raise ValueError("At least one local prompt is required (separate with |)")

    arch, patch_size, temporal_stride = detect_model_type(model)

    samples = latent["samples"]
    latent_frames = samples.shape[2]
    tokens_per_frame = (samples.shape[3] // patch_size[1]) * (samples.shape[4] // patch_size[2])

    parsed_lengths = None
    if segment_lengths.strip():
        pixel_lengths = [int(x.strip()) for x in segment_lengths.split(",") if x.strip()]
        parsed_lengths = _convert_to_latent_lengths(pixel_lengths, temporal_stride, latent_frames)

    raw_tokenizer = get_raw_tokenizer(clip)
    full_prompt, token_ranges = map_token_indices(raw_tokenizer, global_prompt, locals_list)

    log.info("[PromptRelay] Global: tokens [0:%d] (%d tokens)", token_ranges[0][0], token_ranges[0][0])
    for i, (s, e) in enumerate(token_ranges):
        log.info("[PromptRelay] Segment %d: tokens [%d:%d] (%d tokens)", i, s, e, e - s)

    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(full_prompt))

    effective_lengths = distribute_segment_lengths(len(locals_list), latent_frames, parsed_lengths)

    log.info(
        "[PromptRelay] Latent: %d frames, %d tokens/frame, segments: %s",
        latent_frames, tokens_per_frame, effective_lengths,
    )

    q_token_idx = build_segments(token_ranges, effective_lengths, epsilon, relay_options)
    mask_fn = create_mask_fn(q_token_idx, tokens_per_frame, latent_frames)

    patched = model.clone()
    apply_patches(patched, arch, mask_fn)

    return patched, conditioning


class PromptRelayEncode(io.ComfyNode):
    """Encodes temporal local prompts and patches the model for Prompt Relay."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PromptRelayEncode",
            display_name="Prompt Relay Encode",
            category="conditioning/prompt_relay",
            description=(
                "Encodes a global prompt combined with temporal local prompts and patches the model "
                "for Prompt Relay temporal control. Local prompts are separated by |. "
                "Use a standard CLIPTextEncode for the negative prompt."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Latent.Input("latent", tooltip="Empty latent video — dimensions are read from its shape."),
                io.String.Input(
                    "global_prompt", multiline=True, default="",
                    tooltip="Conditions the entire video. Anchors persistent characters, objects, and scene context.",
                ),
                io.String.Input(
                    "local_prompts", multiline=True, default="",
                    tooltip="Ordered prompts for each temporal segment, separated by |",
                ),
                io.String.Input(
                    "segment_lengths", default="",
                    tooltip="Comma-separated pixel space frame counts per segment. Leave empty to auto-distribute evenly.",
                ),
                io.Float.Input(
                    "epsilon", default=1e-3, min=1e-6, max=0.99, step=1e-4,
                    tooltip="Penalty decay parameter. Values below ~0.1 all produce sharp boundaries (paper default 0.001). For softer transitions, try 0.5 or higher.",
                ),
                RelayOptions.Input(
                    "relay_options", optional=True,
                    tooltip="Optional advanced per-stream tuning. Connect a Prompt Relay Advanced Options node.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="positive"),
            ],
        )

    @classmethod
    def execute(cls, model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon, relay_options=None) -> io.NodeOutput:
        patched, conditioning = _encode_relay(
            model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon, relay_options,
        )
        return io.NodeOutput(patched, conditioning)


class PromptRelayEncodeTimeline(io.ComfyNode):
    """WYSIWYG timeline variant — segments and lengths come from a visual editor in the node UI."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PromptRelayEncodeTimeline",
            display_name="Prompt Relay Encode (Timeline)",
            category="conditioning/prompt_relay",
            description=(
                "Same as Prompt Relay Encode, but local prompts and segment lengths are edited "
                "visually as draggable blocks on a timeline. The max_frames input only sets the "
                "timeline scale (pixel space) — actual frame count is still read from the latent."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Latent.Input("latent", tooltip="Empty latent video — dimensions are read from its shape."),
                io.String.Input(
                    "global_prompt", multiline=True, default="",
                    tooltip="Conditions the entire video. Anchors persistent characters, objects, and scene context.",
                ),
                io.Int.Input(
                    "max_frames", default=129, min=1, max=10000, step=1,
                    tooltip="Total timeline length in pixel-space frames. Used by the editor for visual scale only.",
                ),
                io.String.Input(
                    "timeline_data", default="",
                    tooltip="JSON state of the timeline editor (auto-managed; do not edit by hand).",
                ),
                io.String.Input(
                    "local_prompts", multiline=True, default="",
                    tooltip="Auto-populated from the timeline editor.",
                ),
                io.String.Input(
                    "segment_lengths", default="",
                    tooltip="Auto-populated from the timeline editor (pixel-space frame counts).",
                ),
                io.Float.Input(
                    "epsilon", default=1e-3, min=1e-6, max=0.99, step=1e-4,
                    tooltip="Penalty decay parameter. Values below ~0.1 all produce sharp boundaries (paper default 0.001). For softer transitions, try 0.5 or higher.",
                ),
                io.Float.Input(
                    "fps", default=24.0, min=0.1, max=240.0, step=0.1, optional=True,
                    tooltip="Frames per second — only affects how time is displayed in the timeline editor when time_units is set to 'seconds'.",
                ),
                io.Combo.Input(
                    "time_units", options=["frames", "seconds"], default="frames", optional=True,
                    tooltip="Display the ruler, segment ranges, length input, and total in frames or seconds. Internal storage is always pixel-space frames.",
                ),
                RelayOptions.Input(
                    "relay_options", optional=True,
                    tooltip="Optional advanced per-stream tuning. Connect a Prompt Relay Advanced Options node.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="positive"),
            ],
        )


    @classmethod
    def execute(cls, model, clip, latent, global_prompt, max_frames, timeline_data, local_prompts, segment_lengths, epsilon, fps=24.0, time_units="frames", relay_options=None) -> io.NodeOutput:
        patched, conditioning = _encode_relay(
            model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon, relay_options,
        )
        return io.NodeOutput(patched, conditioning)


class PromptRelayEncodeInput(io.ComfyNode):
    """API-friendly variant with robust parsing: supports JSON, repaired JSON, and text fallback."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PromptRelayEncodeInput",
            display_name="Prompt Relay Encode (Input)",
            category="conditioning/prompt_relay",
            description=(
                "API-friendly Prompt Relay encoder with robust LLM-generated content parsing.\n\n"
                "Parsing priority:\n"
                "1. Standard JSON\n"
                "2. Repaired JSON (fixes markdown blocks, trailing commas, truncation)\n"
                "3. Text fallback (pipe-separated, numbered lists, multi-line)\n"
                "4. Single prompt fallback\n\n"
                "Recommended JSON format:\n"
                "{\n"
                '  "global_prompt": "Global scene description",\n'
                '  "segments": [\n'
                '    {"prompt": "Segment 1", "length": 100},\n'
                '    {"prompt": "Segment 2", "length": 100}\n'
                "  ],\n"
                '  "epsilon": 0.001\n'
                "}\n\n"
                "Also accepts: pipe-separated text, numbered lists, or plain text."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Latent.Input("latent", tooltip="Empty latent video — dimensions are read from its shape."),
                io.String.Input(
                    "prompt_config", multiline=True, default="",
                    tooltip=(
                        "Prompt configuration (JSON preferred, text fallback supported).\n\n"
                        "JSON format: {\"global_prompt\": \"...\", \"segments\": [{\"prompt\": \"...\", \"length\": 100}, ...]}\n\n"
                        "Text fallback formats:\n"
                        "- Pipe-separated: prompt1 | prompt2 | prompt3\n"
                        "- Numbered list: 1. prompt1\\n2. prompt2\n"
                        "- Multi-line: one prompt per line\n\n"
                        "Length is auto-distributed evenly if not specified."
                    ),
                ),
                RelayOptions.Input(
                    "relay_options", optional=True,
                    tooltip="Optional advanced per-stream tuning. Connect a Prompt Relay Advanced Options node.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="positive"),
            ],
        )

    @classmethod
    def execute(cls, model, clip, latent, prompt_config, relay_options=None) -> io.NodeOutput:
        # 使用多层解析逻辑，支持 JSON 修复和文本兜底
        global_prompt, local_prompts, segment_lengths, epsilon = _parse_prompt_config(prompt_config)

        # 解析层已保证至少有一个 segment；此处仅作最终防御
        if not local_prompts or not local_prompts.strip():
            global_prompt, local_prompts, segment_lengths, epsilon = _minimal_prompt_fallback(
                global_prompt, epsilon,
            )

        patched, conditioning = _encode_relay(
            model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon, relay_options,
        )
        return io.NodeOutput(patched, conditioning)


NODE_CLASS_MAPPINGS = {
    "PromptRelayEncode": PromptRelayEncode,
    "PromptRelayEncodeTimeline": PromptRelayEncodeTimeline,
    "PromptRelayEncodeInput": PromptRelayEncodeInput,
    "PromptRelayAdvancedOptions": PromptRelayAdvancedOptions,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptRelayEncode": "Prompt Relay Encode",
    "PromptRelayEncodeTimeline": "Prompt Relay Encode (Timeline)",
    "PromptRelayEncodeInput": "Prompt Relay Encode (Input)",
    "PromptRelayAdvancedOptions": "Prompt Relay Advanced Options",
}
