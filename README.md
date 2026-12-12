# Minimal LLM Client

A small asynchronous Python client for chat-completion APIs that follow the
OpenAI chat-completions request and response format. It sends a request to
`{base_url}/chat/completions` and returns the first choice's message and usage
metadata.

## Requirements

- Python 3.14 or newer
- An API key for the service you use

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Use

Set your API key in the environment, then create a request and await
`complete()`:

```bash
export OPENAI_API_KEY="your-api-key"
```

```python
import asyncio
import os

import httpx

from llm_client.client import MinimalLLmClient
from llm_client.schemas import ChatRequest, Message


async def main() -> None:
    request = ChatRequest(
        model="gpt-4o-mini",
        messages=[
            Message(role="system", content="Answer clearly and briefly."),
            Message(role="user", content="What is an async function?"),
        ],
    )

    # Manage the HTTP client's lifetime explicitly.
    async with httpx.AsyncClient() as http_client:
        client = MinimalLLmClient(
            api_key=os.environ["OPENAI_API_KEY"],
            http_client=http_client,
        )
        result = await client.complete(request)

    print(result.content)
    print(f"Tokens used: {result.usage.total_tokens}")


asyncio.run(main())
```

The default base URL is `https://api.openai.com/v1`. To use another compatible
endpoint, pass its base URL (without `/chat/completions`) to `MinimalLLmClient`:

```python
client = MinimalLLmClient(
    api_key=os.environ["LLM_API_KEY"],
    base_url="https://llm.example.com/v1",
    http_client=http_client,
)
```

`ChatRequest` requires a non-empty `model` and at least one message. Message
roles may be `system`, `developer`, `user`, or `assistant`; message content must
not be empty. `temperature` defaults to `0.9` (range `0`–`2`) and `max_tokens`
defaults to `512`.

## Results and errors

`complete()` returns a `ChatResult` containing `model`, `content`,
`finish_reason`, and `usage` (`prompt_tokens`, `completion_tokens`, and
`total_tokens`). It accepts responses with a `stop` finish reason. Other
outcomes raise:

- `LLMHTTPError` for HTTP status or connection failures. HTTP status failures
  expose `status_code`.
- `LLMTruncationError` when the response ends because of the token limit
  (`length`).
- `LLMContentFilterError` when the response is blocked by a content filter
  (`content_filter`).
- `LLMClientError` for other finish reasons or malformed responses.

These exceptions are available from `llm_client.exceptions`.

## Tests

Run the test suite with:

```bash
uv run pytest
```

Client tests use `httpx.MockTransport` to simulate responses and failures
locally; they do not call a live API or consume API credits.