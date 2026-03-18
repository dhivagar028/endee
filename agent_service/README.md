# Agent Service

A modular FastAPI-based agent service that:

- accepts user queries
- uses an orchestrator service as a retrieval tool
- keeps short-term conversation memory
- optionally stores important facts back into Endee
- uses an LLM abstraction to generate responses

## Run

```bash
pip install -e .[dev]
uvicorn agent_service.api.main:app --reload --port 9000
```

## Environment variables

All configuration uses the `AGENT_SERVICE_` prefix.

- `AGENT_SERVICE_ORCHESTRATOR_URL`
- `AGENT_SERVICE_ORCHESTRATOR_RETRIEVE_PATH`
- `AGENT_SERVICE_ENDEE_URL`
- `AGENT_SERVICE_ENDEE_STORE_PATH`
- `AGENT_SERVICE_OPENAI_API_KEY`
- `AGENT_SERVICE_OPENAI_MODEL`
- `AGENT_SERVICE_ENABLE_MEMORY_WRITES`
