import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, omit
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionToolUnionParam


class AllTokens:
    def __init__(self, *, timeout: float = 120.0) -> None:
        load_dotenv(Path(__file__).with_name(".env"))
        api_key = os.getenv("ALLTOKENS_API_KEY", "").strip()
        self.model = os.getenv("ALLTOKENS_MODEL", "").strip()
        if not api_key or not self.model:
            raise ValueError("Set ALLTOKENS_API_KEY and ALLTOKENS_MODEL in .env or the environment.")

        self._client = OpenAI(
            base_url="https://api.alltokens.ru/api/v1",
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def complete(
        self,
        messages: list[ChatCompletionMessageParam],
        *,
        tools: list[ChatCompletionToolUnionParam] | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools or omit,
            max_tokens=max_tokens if max_tokens is not None else omit,
        )
