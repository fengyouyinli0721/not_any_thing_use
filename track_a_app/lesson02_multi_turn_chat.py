"""
Track A · 第 2 课：多轮对话记忆 + 亲眼看 DeepSeek 的“缓存命中率”！

【给 C++ 程序员的 Python 极简对照】
- messages.append(...)    ≈ C++ 的 vector.push_back(...)
- def ask_ai(...):        ≈ C++ 的函数定义
- if __name__ == "__main__": ≈ C++ 的 int main()

【本课核心原理】
1. 服务器是“失忆”的，所谓“AI 记得你前面说过的话”，全靠本地代码维护一个 messages 数组：
   - 每次你说话：messages.append({"role": "user", "content": 你的话})
   - 每次把【整个数组】全量发给服务器
   - 收到回复后：messages.append({"role": "assistant", "content": AI 的回复})
2. 动静分离原则：
   - 最前面放固定不变的 system 说明书（不动它！）
   - 后面只往末尾追加新对话（append）
   - 这样服务器就能直接复用前面的 KV Cache 草稿，缓存命中部分收费直接打 1 折！
"""

import os
import sys
import httpx
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

API_KEY = os.environ["OPENAI_API_KEY"]
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
MODEL = os.environ.get("OPENAI_MODEL", "deepseek-chat")

# 故意写一段超过 64 个 Token 的固定 system 说明书（DeepSeek 缓存最小单位是 64 Token）
# 只要这段开头一字不改，第 2 轮以后就能亲眼看到缓存命中！
SYSTEM_PROMPT = (
    "你是一位非常擅长用生活大白话和 C++ 概念讲课的 AI 编程老师。"
    "你的教学原则如下："
    "1. 每次回答尽量简短精炼，控制在 2 到 3 句话以内，不要长篇大论；"
    "2. 禁止堆砌吓人的英文术语，先用生活中的普通例子讲清楚，再顺手类比 C++ 的数组、指针、结构体或循环；"
    "3. 记住学生在前面对话里提到过的所有个人信息（比如名字、喜欢的语言、电脑配置），在后续对话中自然呼应；"
    "4. 语气轻松幽默，像朋友聊天一样，给学生正向鼓励。"
)


def send_chat(messages: list[dict]) -> tuple[str, dict]:
    """把整个聊天记录数组发给 DeepSeek，返回 (AI回复文本, Token账单字典)"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "temperature": 0.3,
        "messages": messages,
    }
    resp = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60.0,
    )
    resp.raise_for_status()
    data = resp.json()
    reply = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return reply, usage


def print_bill(round_idx: int, messages_len: int, usage: dict) -> None:
    """打印本轮账单，重点观察缓存命中数和命中率"""
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    # DeepSeek 会在 usage 里直接返回缓存命中数和未命中数
    hit = usage.get("prompt_cache_hit_tokens", 0)
    miss = usage.get("prompt_cache_miss_tokens", prompt_tokens - hit)
    hit_rate = (hit / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0

    print(
        f"  [第 {round_idx} 轮账单] 发出的数组长度={messages_len}条 | "
        f"输入={prompt_tokens} (缓存命中={hit}, 未命中={miss}, 命中率={hit_rate:.1f}%) | "
        f"输出={completion_tokens}"
    )


def run_demo() -> None:
    """自动跑 3 轮连续对话，演示多轮记忆 + 缓存命中率变化"""
    # 核心数据结构：相当于 C++ 的 std::vector<Message>
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    demo_questions = [
        "你好老师，我叫小陈，我只会 C++，电脑只有 8G 空闲内存。",
        "我想把聊天的历史记录存在程序里，C++ 里用什么容器最合适？",
        "考考你的记忆力：我叫什么名字？我的电脑空闲内存是多少？",
    ]

    for idx, q in enumerate(demo_questions, start=1):
        print(f"\n=== 第 {idx} 轮对话 ===")
        print(f"我：{q}")

        # 1. 把我的新问题 append 到数组末尾
        messages.append({"role": "user", "content": q})

        # 2. 把【目前为止全部历史】打包发给服务器
        reply, usage = send_chat(messages)
        print(f"AI：{reply}")

        # 3. 打印账单（看数组怎么变长、缓存怎么命中！）
        print_bill(idx, len(messages), usage)

        # 4. 关键一步：把 AI 的回复也 append 进数组，否则下一轮它忘了自己说过啥！
        messages.append({"role": "assistant", "content": reply})


def run_interactive() -> None:
    """交互式终端聊天：你可以自己随便聊，输入 /clear 清空记忆，输入 /quit 退出"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    round_idx = 0
    print("=== 进入多轮聊天室（输入 /clear 清空记忆，输入 /quit 退出）===")

    while True:
        user_input = input("\n你：").strip()
        if not user_input:
            continue
        if user_input == "/quit":
            print("拜拜！")
            break
        if user_input == "/clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            round_idx = 0
            print("已清空聊天数组，AI 恢复出厂失忆状态！")
            continue

        round_idx += 1
        messages.append({"role": "user", "content": user_input})
        reply, usage = send_chat(messages)
        print(f"AI：{reply}")
        print_bill(round_idx, len(messages), usage)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    else:
        run_interactive()
