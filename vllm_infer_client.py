#!/usr/bin/env python3
"""
vllm_infer_client.py — vLLM 部署后的推理客户端

前置: vLLM 服务已启动
    python -m vllm.entrypoints.openai.api_server \
        --model /emtion_unsloth/vllm_model \
        --dtype bfloat16 --max-model-len 1024 --port 8000

用法:
    python vllm_infer_client.py
    python vllm_infer_client.py --url http://localhost:8000
    python vllm_infer_client.py --input data.jsonl --output results.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("请安装 openai: pip install openai")
    sys.exit(1)

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8000", help="vLLM 服务地址")
parser.add_argument("--model", default=None, help="模型名，默认自动获取")
parser.add_argument("--input", default=None, help="输入 JSONL 文件（批量模式）")
parser.add_argument("--output", default=None, help="输出 JSONL 文件")
args = parser.parse_args()

client = OpenAI(base_url=f"{args.url}/v1", api_key="EMPTY")

# 获取可用模型
if not args.model:
    models = client.models.list()
    args.model = models.data[0].id if models.data else "default"
    print(f"自动选择模型: {args.model}")

LABEL_RE = re.compile(r'"emotion"\s*:\s*"(正面|负面|中性)"')


def smart_truncate(text: str, max_chars: int = 400) -> str:
    if len(text) <= max_chars:
        return text
    sentences = re.split(r"([。！？])", text)
    result = ""
    for i in range(0, len(sentences) - 1, 2):
        sent = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
        if len(result) + len(sent) > max_chars:
            break
        result += sent
    return result.strip() or text[:max_chars]


def build_prompt(
    car_company: str = "",
    brand: str = "",
    model_name: str = "",
    platform: str = "",
    pub_type: str = "",
    title: str = "",
    content: str = "",
) -> str:
    parts = []
    for val, label in [(car_company, "车企"), (brand, "品牌"), (model_name, "车型")]:
        if val and val not in ("nan", "-", ""):
            parts.append(f"{label}：{val}")
    monitor = "，".join(parts) if parts else "长安"

    src_parts = []
    for val, label in [(platform, "平台"), (pub_type, "发布者")]:
        if val and val not in ("nan", "-", ""):
            src_parts.append(f"{label}：{val}")
    source = "，".join(src_parts)

    prompt = (
        "你是一个专业的舆情监测分析助手。请根据提供的文章信息，"
        "以监测对象为判断主体，判断文章的情感调性。\n\n"
        f"【监测对象】{monitor}\n"
    )
    if source:
        prompt += f"【来源】{source}\n"
    if title:
        prompt += f"【标题】{title[:200]}\n"
    if content:
        prompt += f"【内容】{smart_truncate(content, max_chars=400)}\n"
    prompt += (
        "\n请严格按以下 JSON 格式输出，不要输出其他内容。\n"
        '{"data": {"emotion": "正面/负面/中性(答案唯一)"}}'
    )
    return prompt.strip()


def predict(text: str) -> str:
    resp = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": text}],
        max_tokens=32,
        temperature=1.0,
        top_p=0.95,
    )
    raw = resp.choices[0].message.content
    m = LABEL_RE.search(raw)
    return m.group(1) if m else "中性"


# ── 交互模式 ──
if not args.input:
    print("\n交互模式 — 输入文章信息，Ctrl+C 退出\n")
    while True:
        try:
            title = input("标题: ").strip()
            content = input("内容: ").strip()
            car_company = input("车企 (回车跳过): ").strip()
            brand = input("品牌 (回车跳过): ").strip()
            model_name = input("车型 (回车跳过): ").strip()

            prompt = build_prompt(
                car_company=car_company, brand=brand, model_name=model_name,
                title=title, content=content,
            )
            label = predict(prompt)
            print(f"\n>>> 情感调性: {label}\n")
        except (KeyboardInterrupt, EOFError):
            print("\n退出")
            break

# ── 批量模式 ──
else:
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix(".result.jsonl")

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        lines = [l.strip() for l in fin if l.strip()]
        print(f"批量推理: {len(lines)} 条 → {output_path}")

        for i, line in enumerate(lines):
            item = json.loads(line)
            # 支持 raw 数据（有 title/content 字段）和 messages 格式
            if "messages" in item:
                user_content = item["messages"][0]["content"]
            else:
                user_content = build_prompt(
                    car_company=item.get("car_company", ""),
                    brand=item.get("brand", ""),
                    model_name=item.get("model", ""),
                    platform=item.get("platform", ""),
                    pub_type=item.get("pub_type", ""),
                    title=item.get("title", ""),
                    content=item.get("content", ""),
                )
            label = predict(user_content)
            result = {**item, "predicted_label": label}
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

            if (i + 1) % 100 == 0:
                print(f"  进度: {i + 1}/{len(lines)}")

    print(f"完成! 结果已保存: {output_path}")
