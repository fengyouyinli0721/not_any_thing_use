"""
Track A · 第 3 课：结构化输出（Structured Outputs）—— 把 AI 关进确定性的笼子！

【给 C++ 程序员的极简对照】
- class StudyNote(BaseModel):  ≈ C++ 里带自动类型检查和反序列化的 struct！
- Field(ge=1, le=5)            ≈ 构造函数里的 assert(1 <= x && x <= 5)

【本课核心原理】
前两课 AI 吐出来的都是“给人看的自然语言”，程序没法直接做 if/else 判断。
今天用两把锁，强迫 AI 像调用函数返回结构体一样，稳定输出标准 JSON：
1. 接口锁：在请求体里加上 "response_format": {"type": "json_object"}，
   服务器底层采样时会限制它，必须吐出合法 JSON 格式！
2. 校验锁：用 Pydantic 把 JSON 塞进我们定义好的 struct 里，
   少字段、类型错（比如把数字写成英文）当场拦截报错！
"""

import json
import os
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

API_KEY = os.environ["OPENAI_API_KEY"]
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
MODEL = os.environ.get("OPENAI_MODEL", "deepseek-chat")


# 1. 定义我们想要的“目标结构体”（相当于 C++ 的 struct）
class StudyNote(BaseModel):
    topic: str = Field(description="一句话概括主题")
    difficulty: int = Field(ge=1, le=5, description="难度评分，必须是 1 到 5 的整数")
    keywords: list[str] = Field(description="提取 3 个以内的核心关键词")
    need_review: bool = Field(description="是否需要重点复习（true/false）")
    next_step: str = Field(description="接下来最具体的一步行动建议")


def extract_note(raw_text: str) -> StudyNote:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    # 告诉模型必须严格按这个 JSON 字段格式输出
    system_prompt = (
        "你是一个信息提取器，只负责把用户的杂乱笔记提取成严格的 JSON 对象。"
        "必须包含且仅包含以下 5 个字段：\n"
        '{"topic": "string", "difficulty": 1到5的整数, "keywords": ["string"], '
        '"need_review": true或false, "next_step": "string"}'
    )

    payload = {
        "model": MODEL,
        "temperature": 0.0,  # 提取结构化数据一律用 0，越死板越好！
        # 【关键锁 1】开启 JSON Mode，强制模型只能吐合法 JSON
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_text},
        ],
    }

    resp = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60.0,
        trust_env=False,  # 直连 DeepSeek 官方 API，避免受本机代理软件自签名证书影响
    )
    resp.raise_for_status()
    raw_json_str = resp.json()["choices"][0]["message"]["content"]

    print("=== 1. DeepSeek 吐出的原始 JSON 字符串 ===")
    print(raw_json_str)

    # 【关键锁 2】用 Pydantic 把 JSON 字符串直接解析成强类型结构体
    data_dict = json.loads(raw_json_str)
    note = StudyNote.model_validate(data_dict)
    return note


if __name__ == "__main__":
    messy_note = (
        "今天学了大模型底层怎么用 KV Cache 省掉重复计算，还有把 4 字节 float "
        "压成 1 字节 int8 省内存。感觉 KV Cache 那块老是和哈希表搞混，得再看两遍！"
    )

    print("=== 0. 杂乱的原始输入 ===")
    print(messy_note, "\n")

    note = extract_note(messy_note)

    print("\n=== 2. 解析成强类型结构体后，程序直接消费字段 ===")
    print(f"主题 (topic)      : {note.topic}")
    print(f"难度 (difficulty) : {note.difficulty} / 5 (类型: {type(note.difficulty).__name__})")
    print(f"关键词 (keywords) : {note.keywords}")
    print(f"需要复习?         : {note.need_review}")

    # 真正的工程价值在这里：下游代码可以直接写确定的 if / else 逻辑！
    if note.need_review or note.difficulty >= 4:
        print(f"--> [程序自动触发动作] 已加入错题复习清单！下一步：{note.next_step}")
    else:
        print("--> [程序自动触发动作] 已掌握，直接归档！")
