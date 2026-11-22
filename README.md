# AI Software Factory

An AI-driven software factory: a runtime that processes tasks with LLM agents (Anthropic).

> **Status:** early development. The configuration layer, the `Task` domain model, the LLM
> domain model and a Claude adapter are in place, and `factory ask` sends a single prompt to
> Claude. Agents, tool execution and the task queue are not implemented yet.

## Requirements

- Python 3.13+
- Anthropic credentials, to use `factory ask` (see [Credentials](#credentials))

## Installation

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

This installs the package in editable mode, the `factory` command and the development
tools: pytest, mypy, isort, black and httpx2 (used by the tests to build Anthropic SDK
errors).

## Credentials

`factory ask` calls the Claude API. Credentials are resolved by the Anthropic SDK, from
either:

- the `ANTHROPIC_API_KEY` environment variable, or
- a profile created with `ant auth login`.

```bash
export ANTHROPIC_API_KEY=...
```

The factory does not load `.env` files. Never put keys in `factory.yaml`.

## Usage

Run commands from the project root (the default config path is relative to the current
directory). List all commands with `factory --help`. Every command accepts
`--config`/`-c` to use a different config file:

```bash
factory info --config path/to/factory.yaml
```

### `factory info`

Shows the factory status:

```bash
factory info
```

```
AI Software Factory
-------------------
Version:       0.1.0
Environment:   local
Provider:      anthropic
Runtime:       ready
Active agents: 0
Active tasks:  0
```

### `factory ask`

Sends a single prompt to the configured model and prints the response:

```bash
factory ask "Explain event-driven architecture"
```

```
AI Software Factory
-------------------

Provider: Anthropic
Model: claude-sonnet-5-5

Response:
Event-driven architecture is...

-------------------
Input tokens: 12
Output tokens: 150
Stop reason: end_turn
Request ID: req_018EeWyXxfu5pfWkrYcMdjWG
```

- The response is printed block by block, in the order the model returned them. A text
  block is printed as-is; a tool call is printed as
  `Tool call: <name> <arguments as JSON> (id: <tool_use_id>)`. Tools are not executed yet.
- If the model stopped for a reason other than `end_turn` (e.g. `max_tokens`, `refusal`),
  a warning is printed after the response.
- The request ID identifies the call on Anthropic's side; include it when reporting an
  issue.
- Errors (missing credentials, rate limits, network problems, API errors) are printed as
  a single message, with the request ID when available, and the command exits with
  code 1. An empty prompt is rejected before anything is sent.

## Configuration

The factory is configured with `config/factory.yaml`:

```yaml
factory:
  name: software-factory
  environment: local

llm:
  provider: anthropic
  model: claude-sonnet-5-5
  max_output_tokens: 2048

runtime:
  workspace: ./workspace
  max_iterations: 10
```

The config is validated on load. If any rule is broken, the factory does not start and every
error is reported:

| Field                   | Rule                                          |
|-------------------------|-----------------------------------------------|
| `factory.name`          | non-empty string                              |
| `factory.environment`   | `local`                                       |
| `llm.provider`          | `anthropic`                                   |
| `llm.model`             | non-empty string                              |
| `llm.max_output_tokens` | integer greater than 0 (`"2048"` is rejected) |
| `runtime.workspace`     | non-empty path                                |
| `runtime.max_iterations`| integer greater than 0 (`"10"` is rejected)   |

All fields are required and unknown keys are rejected, so a typo such as `max_iteration`
is reported instead of silently ignored.

Example of an invalid config:

```
Invalid config in config/factory.yaml (3 error(s)):
  - llm.model: String should have at least 1 character (got '')
  - llm.max_output_tokens: Input should be greater than 0 (got 0)
  - runtime.max_iterations: Input should be greater than 0 (got -10)
```

## Architecture

The code follows a hexagonal (ports and adapters) architecture. Dependencies point inwards:
the domain depends on nothing, and only the infrastructure knows about the Anthropic SDK.

| Layer            | Responsibility                                                           |
|------------------|--------------------------------------------------------------------------|
| `domain`         | Immutable Pydantic models: `Task`, and the LLM request/response model     |
| `application`    | The `LLMProvider` port and use cases (`AskLLM`)                           |
| `infrastructure` | Adapters: config loading, `AnthropicProvider` (Claude Messages API)       |
| `bootstrap.py`   | Composition root: builds the use case with the configured `LLMProvider`  |
| `cli`            | The `factory` command; uses the use case, never the SDK directly          |

Flow of `factory ask`:

```
CLI  ->  LLMRequest  ->  AskLLM  ->  LLMProvider (port)  ->  AnthropicProvider  ->  Claude API
CLI  <-  LLMResponse <-  AskLLM  <-  LLMProvider (port)  <-  AnthropicProvider  <-
```

### LLM domain model

- `LLMRequest`: model, optional system prompt, at least one `LLMMessage`, and an output
  token limit.
- `LLMMessage`: a role (`user` or `assistant`) and a non-empty list of blocks.
- `LLMResponse`: a list of content blocks, the model, the stop reason, token usage
  (`input_tokens`, `output_tokens`, `total_tokens`) and the provider's request ID.
- Blocks (`domain/llm/blocks.py`):

  | Block             | Fields                                | Used in                |
  |-------------------|---------------------------------------|------------------------|
  | `TextBlock`       | `text`                                | messages and responses |
  | `ToolUseBlock`    | `tool_name`, `args` (JSON), `tool_use_id` | messages and responses |
  | `ToolResultBlock` | `tool_use_id`, `content`              | messages               |

`AnthropicProvider` maps the domain to the Messages API and back. Response blocks keep
their order. Thinking blocks are skipped on purpose, as they are not part of the domain yet.
Any other unsupported block type raises an error instead of being dropped silently, so no
information from the model is lost without notice.

## Project structure

```
config/
  factory.yaml                  # factory configuration
src/software_factory/
  bootstrap.py                  # composition root
  domain/
    types.py                    # shared types: NonEmptyStr, Model, JSONValue
    task.py                     # Task model and TaskStatus
    llm/
      blocks.py                 # TextBlock, ToolUseBlock, ToolResultBlock
      message.py                # LLMMessage, MessageRole
      request.py                # LLMRequest
      response.py               # LLMResponse, LLMUsage, StopReason
  application/
    ports/
      llm_provider.py           # LLMProvider port, LLMProviderError
    use_cases/
      ask_llm.py                # AskLLM use case
  infrastructure/
    config/
      schema.py                 # Pydantic models describing a valid config
      loader.py                 # load_config(): read YAML, validate, return FactoryConfig
    llm/
      anthropic_provider.py     # AnthropicProvider: Claude Messages API adapter
  cli/
    app.py                      # `factory` CLI (Typer)
tests/                          # pytest test suite
```

## Development

Common tasks are defined in the `justfile` (requires [just](https://github.com/casey/just)):

| Command             | What it does                                           |
|---------------------|--------------------------------------------------------|
| `just test`         | run the tests (`pytest`)                               |
| `just typecheck`    | strict type checking (`mypy src/`)                     |
| `just format`       | format the code (`isort`, `black`)                     |
| `just format-check` | check formatting without changing files                |
| `just quality`      | formatting check, lint, type checking and tests        |
| `just ci`           | formatting check, type checking and tests              |

The tests never call the Claude API: the SDK client is replaced with a mock, so they need
neither credentials nor network access.
