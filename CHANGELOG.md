# Changelog

## 4.1.0

### Changed

- Require Python 3.11 or later. Python 3.10 reached end of life in October 2026; Python 3.10 users can stay on 4.0.0.

### Security

- Require `langsmith>=0.16.11`, which replaces `orjson` with the patched fork `meteorjson` (CVE-2026-120506). No fixed `orjson` release exists. If you also use LangGraph, upgrade `langgraph-sdk`, which older releases pair with `orjson`. Upgrading does not remove an `orjson` that is already installed: once nothing needs it, run `pip uninstall orjson`.

## 4.0.0

### Breaking

- Require `nimble_python>=1.2.0,<2.0.0` (incompatible with trees pinned to 0.x or 1.0/1.1)
- URL extract paths call `client.extract.run(...)` (SDK 1.x resource API)
- Deprecated `NimbleAgentListTool` no longer accepts `search` / `managed_by` / `privacy` (Extract Templates list has no equivalent filters)
- Deprecated `NimbleAgentListTool` / `NimbleAgentGetTool` return Extract Templates shapes (no legacy `managed_by` / `description` / `is_public` / `input_properties`)
- Toolkit flag `include_web_search_agents` replaces never-released `include_agents`
- Agent API V2 tool names use the `nimble_web_search_agent_*` prefix (see Added)

### Added

- Extract Templates tools: `NimbleExtractTemplateListTool`, `NimbleExtractTemplateGetTool`, `NimbleExtractTemplateRunTool` (`nimble_extract_template_*`)
- Agent API V2 tools (resumable start/status/result):
  - `nimble_web_search_agents_list`
  - `nimble_web_search_agent_templates_list`
  - `nimble_web_search_agent_create`
  - `nimble_web_search_agent_run_start` / `run_status` / `run_result`
- `nimble_web_search_agent_run_start` supports Mode 1 (`agent_name`), Mode 2 (`agent_id`), Mode 3 (anonymous), plus `skill` / `use_case` / `sources` / `output_schema` / `input_data` / `effort`
- Toolkit flags: `include_extract_templates`, `include_web_search_agents`
- Attribution via SDK `client_source="langchain-nimble"`

### Deprecated

- `NimbleAgentListTool` / `NimbleAgentGetTool` / `NimbleAgentRunTool` wrap Extract Templates and emit `DeprecationWarning`; prefer `nimble_extract_template_*`
- `NimbleToolkit(include_agent=True)` — prefer `include_extract_templates` (or `include_web_search_agents` for research)

### Notes

- Legacy `nimble_agent_*` names are **not** repointed to Agent API V2 research agents
- Agent API V2 tools are resumable; they do not poll inside one call
- Failed Agent API V2 results raise `ToolException` (aligned with Extract Template non-success handling)
- Default bootstrap for LangChain: **Mode 1** (`agent_name`) because tool sessions are typically stateless; Mode 2 when the host persists `wsa_…`
- `agent_name` / `use_case` / `skill` are typed kwargs on `agents.run` / `agents.runs.create` (`nimble_python>=1.2.0`)
- SSE `/events` tool is an intentional gap (pass `enable_events` if you consume events outside this package)
- Ticket DoD slug `langchain` vs playbook `langchain-nimble`: package uses **`langchain-nimble`**
