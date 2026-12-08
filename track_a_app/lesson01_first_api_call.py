"""
Track A · 第 1 课：不装任何大模型框架，直接发一条 HTTP 请求调通 DeepSeek！

【给 C++ 程序员的 Python 极简对照】
- import os / httpx / dotenv   ≈ C++ 的 #include <...>
- dict = {"key": "value"}      ≈ C++ 的 std::unordered_map / JSON 对象
- list = [item1, item2]        ≈ C++ 的 std::vector
- print(f"结果: {x}")          ≈ C++ 的 printf("结果: %s\n", x)

【本课核心原理】
所谓“调用大模型 API”，底层根本没有任何黑魔法：
就是用 HTTP POST，把你的【门禁卡 (API Key)】和【聊天记录数组 (messages)】打包成 JSON 发给服务器，
服务器算完后，再返回一段 JSON（里面装着 AI 的回复内容 + 本次消耗的 Token 数量）。
"""

import os
import httpx
from dotenv import load_dotenv

# 1. 从本地 .env 文件读取密钥和地址（绝不把 Key 写死在代码里！）
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

API_KEY = os.environ["OPENAI_API_KEY"]
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
MODEL = os.environ.get("OPENAI_MODEL", "deepseek-chat")

# 2. 准备要发给 DeepSeek 服务器的 HTTP 请求头（门禁卡 + 声明发送的是 JSON）
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# 3. 准备请求体（全是大白话 JSON！）
payload = {
    "model": MODEL,
    # 温度（第 6 课学过！）：0.2 代表严谨，1.0 代表更有创意
    "temperature": 0.2,
    # 聊天记录数组：每条消息都有 role（谁说的）和 content（说了什么）
    "messages": [
        {
            "role": "system",
            "content": "你是一个懂 C++ 的幽默老师，用两句话以内、最通俗的大白话回答问题。",
        },
        {
            "role": "user",
            "content": "用 C++ 的概念打个比方，大模型 API 到底是什么？",
        },
    ],
}

print(f"正在向 {BASE_URL}/chat/completions 发送 HTTP POST 请求...\n")

# 4. 发包！等待远方 Linux 服务器上的大模型算完并返回 JSON
response = httpx.post(
    f"{BASE_URL}/chat/completions",
    headers=headers,
    json=payload,
    timeout=60.0,
)
response.raise_for_status()  # 如果 HTTP 状态码不是 200（比如 401 密钥错、402 没余额），立刻报错

data = response.json()

# 5. 从返回的 JSON 里拆出 AI 的回答和 Token 账单
reply = data["choices"][0]["message"]["content"]
usage = data["usage"]

print("=== DeepSeek 回复 ===")
print(reply)
print("\n=== 本次 Token 账单（第 4 课学的 BPE 分词数量！）===")
print(f"输入 Token（你的提问）: {usage['prompt_tokens']}")
print(f"输出 Token（AI 的回答）: {usage['completion_tokens']}")
print(f"合计 Token            : {usage['total_tokens']}")
