import httpx
from pydantic import ValidationError

from llm_client import exceptions
from llm_client.schemas import ChatRequest, ChatResult, Message, UsageMetadata


class MinimalLLmClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._http_client = http_client

    async def complete(self, request: ChatRequest) -> ChatResult:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=30, write=5, pool=5)
            )
        try:
            response = await self._http_client.post(
                f"{self._base_url}/chat/completions",
                json=request.model_dump(),
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
            raw_data = response.json()
            choice = Message.model_validate(raw_data["choices"][0]["message"])
            llm_response = ChatResult(
                model=raw_data["model"],
                content=choice.content,
                finish_reason=raw_data["choices"][0]["finish_reason"],
                usage=UsageMetadata.model_validate(raw_data["usage"]),
            )
            if llm_response.finish_reason == "length":
                raise exceptions.LLMTruncationError
            if llm_response.finish_reason == "content_filter":
                raise exceptions.LLMContentFilterError
            if llm_response.finish_reason != "stop":
                raise exceptions.LLMClientError
            return llm_response
        except httpx.HTTPStatusError as exc:
            raise exceptions.LLMHTTPError(
                exc.response.status_code, exc.response.text
            ) from exc
        except httpx.RequestError:
            raise exceptions.LLMHTTPError(500, "The remote server is not reachable")
        except (ValidationError, KeyError, IndexError, ValueError) as exc:
            raise exceptions.LLMClientError from exc
