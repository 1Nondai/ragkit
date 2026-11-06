"""
LLM 抽象：在线模型 + 离线兜底。

为什么要兜底：这个项目要在"没网、没 Key"的机器上也能演示和跑 CI。
在线不可用时自动切到 `ExtractiveLLM`——它不做生成，只从检索到的上下文里
抽取句子拼成答案并附引用。**它的作用是证明链路通，不是证明效果好**；
文档与评测里都必须如实标注这一点。
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

logger = logging.getLogger("ragkit.llm")


@runtime_checkable
# 同 embeddings 的 Protocol：有 invoke / invoke_messages 就能当聊天模型用
class ChatModel(Protocol):
    """聊天模型接口：invoke 收单字符串，invoke_messages 收多模态消息。"""
    name: str

    def invoke(self, prompt: str) -> str: ...

    def invoke_messages(self, messages: list[dict]) -> str: ...


def supports_vision(chat: object) -> bool:  #这个时判断chat是否支持视觉输入
    """这个 chat 实现能不能吃多模态消息（图 + 文字）。

    鸭子类型判定：有 invoke_messages 方法且不是离线抽取模型
    （ExtractiveLLM 的 invoke_messages 会把图丢掉，所以不算）。
    这样未来的新 provider 只要实现了 invoke_messages 就自动支持视觉。
    """
    return not isinstance(chat, ExtractiveLLM) and callable(
        getattr(chat, "invoke_messages", None)
    )


class OpenAICompatChat:
    """OpenAI 兼容聊天接口（DeepSeek / 通义 / 智谱 / OpenAI 都可用）。"""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout: float = 60.0,
        # 重试 2 次够了：网络抖动通常第一次就恢复；再多会放大延迟，而且重试也可能重复计费
        max_retries: int = 2,
    ) -> None:
        self.name = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = None

    def _ensure(self):  #惰性初始化，只在需要时才创建客户端
        if self._client is None:
            from langchain_openai import ChatOpenAI

            kwargs = {
                "model": self.name,
                "temperature": self.temperature,
                "timeout": self.timeout,
                "max_retries": self.max_retries,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._client = ChatOpenAI(**kwargs)
        return self._client

    def invoke(self, prompt: str) -> str:
        """纯文本调用（大多数节点用这条）。"""
        resp = self._ensure().invoke(prompt)
        # langchain 返回的是 AIMessage，各版本字段不一致：取不到 content 就退化成字符串，
        # 避免 SDK 升级后这里直接 AttributeError
        return getattr(resp, "content", str(resp))

    def invoke_messages(self, messages: list[dict]) -> str:
        """多模态消息调用：messages 是 OpenAI 格式（content 可为数组，
        内含 image_url 块）。生成答案时命中图片块就走这条路。
        """
        resp = self._ensure().invoke(messages)
        return getattr(resp, "content", str(resp))  # 从响应中提取 content 字段，找不到则返回响应的字符串


class ExtractiveLLM:
    """离线兜底：从上下文中抽取最相关句子拼答案（无生成能力）。

    策略：
      1. 把上下文按句切开；
      2. 用问题里的词（英文词 + 中文双字）给句子打分；
      3. 取 top-N 句，附引用标记。
    适用于演示/测试，**不能**用来评估答案质量。
    """

    def __init__(self, max_sentences: int = 3) -> None:
        self.name = "extractive-offline"
        self.max_sentences = max_sentences

    @staticmethod   # 静态方法，不需要实例化
    def _terms(text: str) -> set:
        import re
        terms = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
        terms |= {
            text[i : i + 2]
            for i in range(len(text or "") - 1)
            # 中文按双字切：单字太泛（「的」「是」到处都是），双字才有区分度
            if all("\u4e00" <= ch <= "\u9fff" for ch in text[i : i + 2])
        }
        return {t for t in terms if t.strip()}

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        import re

        # lookbehind 在标点之后切：标点留在句子里，拼回答案时读着才正常
        parts = re.split(r"(?<=[。！？.!?;；\n])", text or "")
        return [p.strip() for p in parts if p and p.strip()]

    def invoke(self, prompt: str) -> str:
        # 提示词里用【上下文】/【问题】分段（见 graph/prompts.py），这里按同样的标记切
        """纯文本调用（大多数节点用这条）。"""
        context, question = prompt, ""
        for sep in ("【问题】", "[问题]"):
            if sep in prompt:
                ctx_part, question = prompt.split(sep, 1)
                for ctx_sep in ("【上下文】", "[上下文]"):
                    if ctx_sep in ctx_part:
                        context = ctx_part.split(ctx_sep, -1)[-1]
                        break
                break

        q_terms = self._terms(question)
        sentences = self._split_sentences(context)
        scored = []
        for s in sentences:
            # 跳过引用标记行（「[1] 来源: xxx」）：里面全是文档名，参与打分会把无关句子顶上来
            if s.startswith("[") and "来源" in s[:20]:
                continue                       # 跳过引用标记行
            # 除以「问题词数」而不是句子词数：要衡量的是问题被覆盖了多少；
            # or 1 是防除零，问题是纯符号时 q_terms 为空
            overlap = len(q_terms & self._terms(s)) / (len(q_terms) or 1)
            scored.append((overlap, s))
        scored.sort(key=lambda x: x[0], reverse=True)

        picked = [s for _, s in scored[: self.max_sentences]]
        if not picked:
            return "未检索到可用于作答的内容（离线模式，无生成能力）。"
        body = "\n".join(f"- {s}" for s in picked)
        return (
            f"{body}\n\n"
            "> 说明：当前为**离线兜底模式**，未连接大模型，"
            "以上为从检索上下文抽取的原文片段，非生成式答案。"
        )

    def invoke_messages(self, messages: list[dict]) -> str:
        """离线兜底的多模态调用：把消息里的文字抽出来，图片直接忽略。"""
        parts: list[str] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
        return self.invoke("\n".join(parts))


def build_chat_model():
    """按配置构造模型；不可用时回落到离线抽取模型（打 WARNING）。"""
    from ragkit.config import get_settings

    s = get_settings().llm
    # 先判 key 再构造：ChatOpenAI 缺 key 时不会立刻报错，要等第一次调用才炸，
    # 那时已经进了请求链路，错误信息也更难定位
    if not s.api_key:
        logger.warning("未配置 LLM_API_KEY，使用离线抽取模型（无生成能力）")
        return ExtractiveLLM()
    try:
        return OpenAICompatChat(
            model=s.model,
            base_url=s.base_url,
            api_key=s.api_key,
            temperature=s.temperature,
            timeout=s.timeout,
        )
    # 初始化失败也要能跑：把「模型配错」从致命错误降级成「这次效果差一点」
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM 初始化失败，回落到离线模型: %s", exc)
        return ExtractiveLLM()
