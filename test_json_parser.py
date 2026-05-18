#!/usr/bin/env python3
"""
PromptRelayEncodeInput JSON 解析兜底方案测试用例

运行方式:
    python test_json_parser.py
"""

import re
import json
import sys

_DEFAULT_FALLBACK_PROMPT = "default prompt"


def _minimal_prompt_fallback(global_prompt: str = "", epsilon: float = 1e-3) -> tuple[str, str, str, float]:
    gp = ""
    if global_prompt is not None:
        try:
            gp = global_prompt.strip() if isinstance(global_prompt, str) else str(global_prompt).strip()
        except Exception:
            gp = ""
    if gp:
        return gp, gp, "", epsilon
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
    
    # 2. 按栈顺序补全截断的括号
    s = _close_unclosed_brackets(s)
    
    # 3. 移除尾随逗号 (trailing commas): {"a": 1,} -> {"a": 1}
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
    
    if _looks_like_json_payload(text):
        return "", [], []
    
    # 限制文本长度防止处理超大输入 (1MB)
    max_length = 1024 * 1024
    if len(text) > max_length:
        text = text[:max_length]
    
    try:
        # 策略 1: 检测 "|" 分隔符 (与现有格式兼容)
        if "|" in text:
            parts = [p.strip() for p in text.split("|") if p.strip()]
            if len(parts) >= 1:
                # 过滤空白段落
                parts = [p for p in parts if p]
                if parts:
                    return parts[0], parts, []
        
        # 策略 2: 检测数字编号列表 (1. xxx, 2. xxx 或 1) xxx, 2) xxx)
        try:
            numbered_pattern = re.compile(r'^\s*(\d+)[.\)]\s*(.+)$', re.MULTILINE)
            numbered_matches = numbered_pattern.findall(text)
            if len(numbered_matches) >= 2:
                segments = [m[1].strip() for m in numbered_matches if m[1].strip()]
                if segments:
                    first_num_pos = text.find(numbered_matches[0][0] + ".")
                    if first_num_pos < 0:
                        first_num_pos = text.find(numbered_matches[0][0] + ")")
                    global_part = text[:first_num_pos].strip() if first_num_pos > 0 else segments[0]
                    return global_part, segments, []
        except re.error:
            pass
        
        # 策略 3: 按换行符分割的多行文本
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if len(lines) >= 2:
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
                    parts = line.split(":", 1)
                    if len(parts) > 1 and parts[1].strip():
                        segments.append(parts[1].strip())
                elif lower_line.startswith("prompt") and ":" in line:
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
                return global_prompt, segments, []
        
        # 策略 4: 单行文本，作为单一 segment
        return text, [text], []
        
    except Exception:
        # 捕获所有异常，返回最基本的兜底结果
        return text, [text], []


def _extract_from_json(data, default_epsilon: float) -> tuple[str, str, str, float]:
    """从解析后的 JSON 数据提取字段，具有完整的类型检查和边界处理"""
    epsilon = default_epsilon
    
    # 确保 data 是字典
    if not isinstance(data, dict):
        # 如果是列表，尝试将其作为 segments
        if isinstance(data, list):
            data = {"segments": data}
        else:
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
                continue
            
            # 确保 prompt 是字符串
            if not isinstance(prompt, str):
                try:
                    prompt = str(prompt) if prompt is not None else ""
                except Exception:
                    prompt = ""
            
            # 跳过完全空的 prompt (只有空白字符也算空)
            if not prompt.strip():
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
    
    return _minimal_prompt_fallback(global_prompt, epsilon)


def _parse_prompt_config(prompt_config) -> tuple[str, str, str, float]:
    """多层解析 prompt_config，永不抛异常。"""
    text = _sanitize_input(prompt_config)
    
    if not text or not text.strip():
        return _minimal_prompt_fallback()
    
    text = text.strip()
    epsilon = 1e-3
    
    # 第 1 层: 标准 JSON 解析
    try:
        data = json.loads(text)
        return _extract_from_json(data, epsilon)
    except json.JSONDecodeError:
        pass
    except Exception:
        pass
    
    # 第 2 层: JSON 修复后解析
    try:
        repaired = _try_repair_json(text)
        data = json.loads(repaired)
        return _extract_from_json(data, epsilon)
    except json.JSONDecodeError:
        pass
    except Exception:
        pass
    
    # 第 3 层: 文本解析兜底
    try:
        global_prompt, segment_prompts, segment_lens = _parse_text_fallback(text)
        
        if segment_prompts:
            local_prompts = " | ".join(segment_prompts)
            segment_lengths = ", ".join(str(l) for l in segment_lens) if segment_lens else ""
            return global_prompt, local_prompts, segment_lengths, epsilon
    except Exception:
        pass
    
    # 第 4 层: 终极兜底
    if text.strip():
        return text, text, "", epsilon
    return _minimal_prompt_fallback()


# ============================================================================
# 测试用例
# ============================================================================

TEST_CASES = [
    # ==================== JSON 格式测试 ====================
    {
        "name": "标准 JSON",
        "input": '''{
            "global_prompt": "A cinematic scene",
            "segments": [
                {"prompt": "Scene 1", "length": 100},
                {"prompt": "Scene 2", "length": 100}
            ]
        }''',
        "expected_segments": 2,
        "expected_parse_method": "json"
    },
    {
        "name": "带 epsilon 的 JSON",
        "input": '''{
            "global_prompt": "Test",
            "segments": [{"prompt": "A", "length": 50}],
            "epsilon": 0.5
        }''',
        "expected_segments": 1,
        "expected_epsilon": 0.5
    },
    {
        "name": "缺少闭合括号",
        "input": '''{
            "global_prompt": "Missing brace",
            "segments": [
                {"prompt": "Segment 1", "length": 60},
                {"prompt": "Segment 2", "length": 60}
            ]
        ''',
        "expected_segments": 2,
        "expected_parse_method": "repaired_json"
    },
    {
        "name": "尾随逗号 + 缺少闭合括号",
        "input": '''{
            "global_prompt": "Trailing comma test",
            "segments": [
                {"prompt": "First", "length": 50},
                {"prompt": "Second", "length": 50},
            ],
        ''',
        "expected_segments": 2,
        "expected_parse_method": "repaired_json"
    },
    {
        "name": "Markdown 代码块包裹",
        "input": '''```json
{
    "global_prompt": "Wrapped in markdown",
    "segments": [
        {"prompt": "Segment A", "length": 80}
    ]
}
```''',
        "expected_segments": 1,
        "expected_parse_method": "repaired_json"
    },
    {
        "name": "单引号 JSON",
        "input": """{'global_prompt': 'Single quotes', 'segments': [{'prompt': 'Test', 'length': 100}]}""",
        "expected_segments": 1,
        "expected_parse_method": "repaired_json"
    },
    {
        "name": "segments 为字符串数组",
        "input": '''{
            "global_prompt": "Simple format",
            "segments": ["Prompt 1", "Prompt 2", "Prompt 3"]
        }''',
        "expected_segments": 3,
        "expected_lengths_empty": True
    },
    {
        "name": "旧格式兼容 (local_prompts 字段)",
        "input": '''{
            "global_prompt": "Old format",
            "local_prompts": "A | B | C",
            "segment_lengths": "50, 50, 50"
        }''',
        "expected_segments": 3
    },
    
    # ==================== 文本格式测试 ====================
    {
        "name": "Pipe 分隔格式",
        "input": "Scene description | Character enters | Dialog happens | Scene ends",
        "expected_segments": 4,
        "expected_parse_method": "text_fallback"
    },
    {
        "name": "数字编号列表",
        "input": """Global scene description
1. First segment prompt
2. Second segment prompt
3. Third segment prompt""",
        "expected_segments": 3,
        "expected_parse_method": "text_fallback"
    },
    {
        "name": "带括号的数字编号",
        "input": """1) Opening scene
2) Middle action
3) Closing scene""",
        "expected_segments": 3,
        "expected_parse_method": "text_fallback"
    },
    {
        "name": "多行文本",
        "input": """First line becomes segment
Second line also segment
Third line too""",
        "expected_segments": 3,
        "expected_parse_method": "text_fallback"
    },
    {
        "name": "带关键词标记",
        "input": """global: The overall scene description
segment: First action
segment: Second action""",
        "expected_segments": 2,
        "expected_parse_method": "text_fallback"
    },
    {
        "name": "单行文本兜底",
        "input": "This is just a single prompt with no structure",
        "expected_segments": 1,
        "expected_parse_method": "text_fallback"
    },
    
    # ==================== 边界情况测试 ====================
    {
        "name": "复杂 LLM 输出 (用户提供的真实案例)",
        "input": '''{
  "global_prompt": "Cinematic medium two-shot, anamorphic lens, shallow depth of field, slow dramatic pacing.",
  "segments": [
    {
      "prompt": "The subjects hold their initial tense posture.",
      "length": 60
    },
    {
      "prompt": "The woman lowers her head sharply.",
      "length": 60
    },
    {
      "prompt": "Camera completes the arc.",
      "length": 60
    },
    {
      "prompt": "The man holds her chin firmly.",
      "length": 61
    }
  ],
''',
        "expected_segments": 4,
        "expected_total_length": 241
    },
    {
        "name": "空 segments 数组",
        "input": '{"global_prompt": "No segments", "segments": []}',
        "expected_segments": 1,
        "expected_local_contains": "No segments",
    },
    {
        "name": "length 为字符串",
        "input": '''{
            "global_prompt": "String length",
            "segments": [{"prompt": "Test", "length": "100"}]
        }''',
        "expected_segments": 1
    },
    {
        "name": "混合有效/无效 segments",
        "input": '''{
            "global_prompt": "Mixed",
            "segments": [
                {"prompt": "Valid", "length": 50},
                null,
                {"prompt": "Also valid", "length": 50}
            ]
        }''',
        "expected_segments": 2
    },
    {
        "name": "Unicode 内容",
        "input": '''{
            "global_prompt": "中文测试场景，包含特殊字符",
            "segments": [
                {"prompt": "第一个片段：人物出场", "length": 100},
                {"prompt": "第二个片段：对话发生", "length": 100}
            ]
        }''',
        "expected_segments": 2
    },
    {
        "name": "超长 prompt",
        "input": '''{
            "global_prompt": "''' + "A" * 1000 + '''",
            "segments": [{"prompt": "''' + "B" * 500 + '''", "length": 100}]
        }''',
        "expected_segments": 1
    },
    
    # ==================== 新增边界情况测试 ====================
    {
        "name": "None 输入 (通过字符串模拟)",
        "input": "",
        "expected_segments": 1,
        "expected_local_contains": "default prompt",
    },
    {
        "name": "仅空白字符",
        "input": "   \n\t\n   ",
        "expected_segments": 1,
        "expected_local_contains": "default prompt",
    },
    {
        "name": "BOM 字符开头",
        "input": '\ufeff{"global_prompt": "BOM test", "segments": [{"prompt": "Test", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "包含控制字符",
        "input": '{"global_prompt": "Control\x00chars", "segments": [{"prompt": "Test", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "负数 length",
        "input": '{"global_prompt": "Negative", "segments": [{"prompt": "Test", "length": -50}]}',
        "expected_segments": 1
    },
    {
        "name": "超大 length 值",
        "input": '{"global_prompt": "Big", "segments": [{"prompt": "Test", "length": 9999999999}]}',
        "expected_segments": 1
    },
    {
        "name": "length 为浮点数",
        "input": '{"global_prompt": "Float", "segments": [{"prompt": "Test", "length": 50.7}]}',
        "expected_segments": 1
    },
    {
        "name": "length 为 null",
        "input": '{"global_prompt": "Null length", "segments": [{"prompt": "Test", "length": null}]}',
        "expected_segments": 1
    },
    {
        "name": "prompt 为 null",
        "input": '{"global_prompt": "Null prompt", "segments": [{"prompt": null, "length": 100}, {"prompt": "Valid", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "prompt 为数字",
        "input": '{"global_prompt": "Number prompt", "segments": [{"prompt": 12345, "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "segments 为字符串数组",
        "input": '{"global_prompt": "String array", "segments": ["Prompt 1", "Prompt 2", "Prompt 3"]}',
        "expected_segments": 3,
        "expected_lengths_empty": True
    },
    {
        "name": "segments 作为 JSON 字符串",
        "input": '{"global_prompt": "Nested", "segments": "[{\\"prompt\\": \\"Test\\", \\"length\\": 100}]"}',
        "expected_segments": 1
    },
    {
        "name": "顶层是数组",
        "input": '[{"prompt": "Direct array 1", "length": 100}, {"prompt": "Direct array 2", "length": 100}]',
        "expected_segments": 2
    },
    {
        "name": "使用 text 替代 prompt",
        "input": '{"global_prompt": "Alt key", "segments": [{"text": "Using text key", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "使用 frames 替代 length",
        "input": '{"global_prompt": "Alt key", "segments": [{"prompt": "Using frames", "frames": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "元组格式 segments",
        "input": '{"global_prompt": "Tuple", "segments": [["Prompt 1", 100], ["Prompt 2", 100]]}',
        "expected_segments": 2
    },
    {
        "name": "只有空白 prompt 的 segments",
        "input": '{"global_prompt": "Empty prompts", "segments": [{"prompt": "  ", "length": 100}, {"prompt": "Valid", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "epsilon 为字符串",
        "input": '{"global_prompt": "Str eps", "segments": [{"prompt": "Test", "length": 100}], "epsilon": "0.5"}',
        "expected_segments": 1,
        "expected_epsilon": 0.5
    },
    {
        "name": "epsilon 超出范围 (太小)",
        "input": '{"global_prompt": "Small eps", "segments": [{"prompt": "Test", "length": 100}], "epsilon": 0.0000001}',
        "expected_segments": 1,
        "expected_epsilon": 1e-3  # 应该保持默认值
    },
    {
        "name": "epsilon 超出范围 (太大)",
        "input": '{"global_prompt": "Big eps", "segments": [{"prompt": "Test", "length": 100}], "epsilon": 1.5}',
        "expected_segments": 1,
        "expected_epsilon": 1e-3  # 应该保持默认值
    },
    {
        "name": "深度嵌套 JSON",
        "input": '{"global_prompt": "Nested", "segments": [{"prompt": "Test", "length": 100, "extra": {"nested": {"deep": true}}}]}',
        "expected_segments": 1
    },
    {
        "name": "旧格式兼容 (local_prompts 字段)",
        "input": '{"global_prompt": "Old format", "local_prompts": "Prompt 1 | Prompt 2", "segment_lengths": "100, 100"}',
        "expected_segments": 2
    },
    {
        "name": "所有 length 为 0",
        "input": '{"global_prompt": "Zero lengths", "segments": [{"prompt": "A", "length": 0}, {"prompt": "B", "length": 0}]}',
        "expected_segments": 2,
        "expected_lengths_empty": True
    },
    {
        "name": "非常多的括号需要修复 (超过限制)",
        "input": '{"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {"i": {"j": {"k": {"l": "deep"',
        "expected_segments": 1  # 应该降级到文本模式
    },
    {
        "name": "混合引号 JSON",
        "input": "{'global_prompt': 'Single quotes', 'segments': [{'prompt': 'Test', 'length': 100}]}",
        "expected_segments": 1
    },
    {
        "name": "Markdown 包裹的截断 JSON",
        "input": '''```json
{
  "global_prompt": "Wrapped and truncated",
  "segments": [
    {"prompt": "Test 1", "length": 60},
    {"prompt": "Test 2", "length": 60
```''',
        "expected_segments": 2
    },
    {
        "name": "包含换行的 prompt",
        "input": '{"global_prompt": "Multi\\nline\\nglobal", "segments": [{"prompt": "Multi\\nline\\nsegment", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "global_prompt 为数字",
        "input": '{"global_prompt": 12345, "segments": [{"prompt": "Test", "length": 100}]}',
        "expected_segments": 1
    },
    {
        "name": "segments 为 null",
        "input": '{"global_prompt": "Null segments", "segments": null}',
        "expected_segments": 1,
        "expected_local_contains": "Null segments",
    },
    {
        "name": "纯 pipe 分隔 (连续多个 pipe)",
        "input": "Prompt A || Prompt B ||| Prompt C",
        "expected_segments": 3
    },
    {
        "name": "数字列表格式 (带前缀文本)",
        "input": """Scene description here:
1. First action happens
2. Second action follows
3. Final action concludes""",
        "expected_segments": 3
    },
]


def run_test(test_case: dict) -> tuple[bool, str]:
    """运行单个测试用例，返回 (是否通过, 详细信息)"""
    name = test_case["name"]
    input_text = test_case["input"]
    
    try:
        global_prompt, local_prompts, segment_lengths, epsilon = _parse_prompt_config(input_text)
        
        # 检查是否期望错误
        if test_case.get("expected_error"):
            if not local_prompts:
                return True, "正确抛出错误 (无 segments)"
            return False, f"期望错误但解析成功: {local_prompts[:50]}..."
        
        # 计算实际 segments 数量
        actual_segments = len([p for p in local_prompts.split("|") if p.strip()])
        expected_segments = test_case.get("expected_segments")
        
        if expected_segments and actual_segments != expected_segments:
            return False, f"segments 数量不匹配: 期望 {expected_segments}, 实际 {actual_segments}"
        
        # 检查 epsilon
        expected_epsilon = test_case.get("expected_epsilon")
        if expected_epsilon and abs(epsilon - expected_epsilon) > 0.0001:
            return False, f"epsilon 不匹配: 期望 {expected_epsilon}, 实际 {epsilon}"
        
        # 检查总长度
        expected_total = test_case.get("expected_total_length")
        if expected_total and segment_lengths:
            actual_total = sum(int(x.strip()) for x in segment_lengths.split(",") if x.strip())
            if actual_total != expected_total:
                return False, f"总长度不匹配: 期望 {expected_total}, 实际 {actual_total}"
        
        # 检查 lengths 是否为空
        if test_case.get("expected_lengths_empty") and segment_lengths:
            return False, f"期望 lengths 为空, 实际: {segment_lengths}"
        
        expected_contains = test_case.get("expected_local_contains")
        if expected_contains and expected_contains not in local_prompts:
            return False, f"local_prompts 应包含 '{expected_contains}', 实际: {local_prompts[:80]}"
        
        return True, f"segments={actual_segments}, lengths='{segment_lengths[:30]}...'" if segment_lengths else f"segments={actual_segments}, auto-distribute"
        
    except Exception as e:
        if test_case.get("expected_error"):
            return True, f"正确抛出异常: {str(e)[:50]}"
        return False, f"意外异常: {str(e)}"


def main():
    print("=" * 70)
    print("PromptRelayEncodeInput JSON 解析兜底方案测试")
    print("=" * 70)
    
    passed = 0
    failed = 0
    
    for i, test_case in enumerate(TEST_CASES, 1):
        name = test_case["name"]
        success, details = run_test(test_case)
        
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"\n[{i:02d}] {name}")
        print(f"     {status}: {details}")
        
        if success:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "=" * 70)
    print(f"测试结果: {passed} 通过, {failed} 失败, 共 {len(TEST_CASES)} 个用例")
    print("=" * 70)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
