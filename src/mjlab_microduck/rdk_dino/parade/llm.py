"""Optional chat replies have no access to the command interpreter."""

import os
from typing import Protocol

import aiohttp


class Responder(Protocol):
    async def reply(self, text: str) -> str: ...


class LocalResponder:
    async def reply(self, text):
        return "嘎嘎，准备好陪你散步啦！" if "好" in text else "小队集合，等你发口令！"


class LLMResponder:
    def __init__(self, base, model):
        if not base.startswith(("https://", "http://127.0.0.1:", "http://localhost:")):
            raise ValueError("使用 HTTPS 或本机推理地址")
        self.base = base.rstrip("/")
        self.model = model

    async def reply(self, text):
        headers = {}
        if key := os.getenv("PARADE_LLM_KEY"):
            headers["Authorization"] = "Bearer " + key
        messages = [
            {"role": "system", "content": "用中文扮演活泼小恐龙，只回复一句简短对话。"},
            {"role": "user", "content": text},
        ]
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session,
            session.post(
                self.base + "/chat/completions",
                headers=headers,
                json={"model": self.model, "messages": messages, "max_tokens": 55},
                allow_redirects=False,
            ) as resp,
        ):
            resp.raise_for_status()
            return (await resp.json())["choices"][0]["message"]["content"][:50]


def responder() -> Responder:
    base = os.getenv("PARADE_LLM_BASE")
    return (
        LLMResponder(base, os.environ["PARADE_LLM_MODEL"]) if base else LocalResponder()
    )
