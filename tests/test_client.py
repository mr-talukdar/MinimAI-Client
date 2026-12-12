import json

import httpx
import pytest

from llm_client import exceptions
from llm_client.client import MinimalLLmClient
from llm_client.schemas import ChatRequest, Message


def make_request() -> ChatRequest:
    return ChatRequest(
        model="test-model",
        messages=[Message(role="user", content="Hello")],
    )


def make_response(finish_reason: str = "stop") -> dict[str, object]:
    return {
        "model": "test-model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "Hello back"},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 2,
            "completion_tokens": 2,
            "total_tokens": 4,
        },
    }


@pytest.mark.asyncio
async def test_complete_sends_request_and_parses_response() -> None:
    request = make_request()
    expected_body = request.model_dump()

    def handler(http_request: httpx.Request) -> httpx.Response:
        assert str(http_request.url) == (
            "https://example.test/v1/chat/completions"
        )
        assert http_request.method == "POST"
        assert http_request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(http_request.content) == expected_body
        return httpx.Response(200, json=make_response())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        client = MinimalLLmClient(
            "test-key", base_url="https://example.test/v1", http_client=http_client
        )
        result = await client.complete(request)

    assert result.model == "test-model"
    assert result.content == "Hello back"
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 2
    assert result.usage.completion_tokens == 2
    assert result.usage.total_tokens == 4


@pytest.mark.asyncio
async def test_complete_translates_http_status_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        client = MinimalLLmClient("test-key", http_client=http_client)

        with pytest.raises(exceptions.LLMHTTPError) as error:
            await client.complete(make_request())

    assert error.value.status_code == 429
    assert str(error.value) == "HTTP 429: rate limit"


@pytest.mark.asyncio
async def test_complete_translates_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        client = MinimalLLmClient("test-key", http_client=http_client)

        with pytest.raises(exceptions.LLMHTTPError) as error:
            await client.complete(make_request())

    assert error.value.status_code == 500
    assert str(error.value) == "HTTP 500: The remote server is not reachable"


@pytest.mark.asyncio
async def test_complete_translates_malformed_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "payload"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        client = MinimalLLmClient("test-key", http_client=http_client)

        with pytest.raises(exceptions.LLMClientError) as error:
            await client.complete(make_request())

    assert type(error.value) is exceptions.LLMClientError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "error_type"),
    [
        ("length", exceptions.LLMTruncationError),
        ("content_filter", exceptions.LLMContentFilterError),
        ("tool_calls", exceptions.LLMClientError),
    ],
)
async def test_complete_rejects_non_stop_finish_reasons(
    finish_reason: str, error_type: type[exceptions.LLMClientError]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=make_response(finish_reason))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        client = MinimalLLmClient("test-key", http_client=http_client)

        with pytest.raises(error_type):
            await client.complete(make_request())
