"""OpenAI-compatible chat completions client tailored for GPT-OSS vLLM and compatible endpoints.

Standard library only so the agent runs on macOS and inside the Halo Docker image without extra installs.
"""

import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

DEFAULT_STOP_TOKENS = ("<|call|>",)
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


class LLMClientError(RuntimeError):
    """The LLM endpoint failed or returned an unusable payload."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    raw_arguments: str


@dataclass(frozen=True)
class LLMReply:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


class LLMClientBase(ABC):
    """Minimal chat interface implemented by OpenAIChatClient and test doubles."""

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        """Send chat messages and OpenAI-format tool schemas, returning the next assistant reply."""


def resolve_tool_name(raw: str, declared: list[str]) -> str:
    """Map a returned tool name to the declared tool it names, as Halo's gpt-oss tool parser does in training.

    A gpt-oss server can glue the harmony channel or constraint word onto the name (`mine<|channel|>commentary`,
    `craftjson`); the real tool is the longest declared name the raw name starts with. A name that starts with no
    declared tool is returned unchanged, for the game to reject."""
    if raw in declared:
        return raw
    prefixes = [name for name in declared if raw.startswith(name)]
    return max(prefixes, key=len) if prefixes else raw


def _parse_tool_calls(raw_calls: list[dict] | None) -> list[ToolCall]:
    if not raw_calls:
        return []
    parsed: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        fn = item.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", "{}")
        if not isinstance(raw_args, str):
            raw_args = json.dumps(raw_args)
        call_id = str(item.get("id") or f"call_{idx}")
        parsed.append(ToolCall(id=call_id, name=name, raw_arguments=raw_args))
    return parsed


def _parse_completion(payload: dict) -> LLMReply:
    choices = payload.get("choices")
    if not choices or not isinstance(choices, list):
        raise LLMClientError(f"chat completion response has no choices: {payload!r}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    return LLMReply(
        content=content if isinstance(content, str) else str(content),
        reasoning=reasoning if isinstance(reasoning, str) else str(reasoning),
        tool_calls=_parse_tool_calls(message.get("tool_calls")),
        finish_reason=str(choice.get("finish_reason") or ""),
        usage=payload.get("usage") or {},
    )


class OpenAIChatClient(LLMClientBase):
    """HTTP client for OpenAI-compatible /v1/chat/completions servers (vLLM, HF Router, OpenRouter)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        reasoning_effort: str = "",
        timeout: float = 300.0,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
        extra_body: dict | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.stop = tuple(stop)
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.extra_body = dict(extra_body or {})

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        # Top-level field: the template kwarg the harmony system message renders ("Reasoning: low").
        # The Responses-API shape extra_body={"reasoning": {"effort": ...}} is silently ignored by vLLM.
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.stop:
            body["stop"] = list(self.stop)
        payload = self._post("/chat/completions", body)
        reply = _parse_completion(payload)
        declared = [tool["function"]["name"] for tool in tools]
        calls = [replace(call, name=resolve_tool_name(call.name, declared)) for call in reply.tool_calls]
        return replace(reply, tool_calls=calls)

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url + path

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(url, data=data, method="POST", headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                last_error = LLMClientError(f"POST {url} returned {error.code}: {detail}")
                if error.code not in RETRYABLE_HTTP_CODES or attempt == self.max_retries:
                    raise last_error from error
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = LLMClientError(f"POST {url} failed: {error}")
                if attempt == self.max_retries:
                    raise last_error from error
            time.sleep(self.retry_backoff * (2**attempt))

        raise LLMClientError(f"POST {url} exhausted retries: {last_error}")
