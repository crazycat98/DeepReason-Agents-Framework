# OpenCode Agent Stack

This project uses OpenCode as the agent foundation. Do not continue the old local Python agent framework as the primary runtime unless the user explicitly asks for legacy migration.

## Architecture Direction

- Prefer OpenCode native capabilities before writing framework code: agents, subagents, permissions, commands, skills, MCP, sessions, export/import, `run`, `serve`, and snapshots.
- Treat Codex CLI, Claude Code/OpenClaude, Aider, OpenHands, Goose, LangGraph, Pydantic AI, LlamaIndex, Haystack, Mem0, and Letta as upstream references or external tools, not as modules to reimplement.
- The goal is minimal custom work. If a capability can be provided by OpenCode configuration, a skill, an MCP server, or an upstream tool wrapper, use that path.
- Any new custom code must be a thin adapter with a clear reason: invoking an upstream tool, converting formats, running evaluations, or bridging a missing MCP endpoint.

## Agent Use

- Use `architect` for bottom-layer architecture decisions, framework selection, and capability mapping.
- Use `researcher` for read-only upstream comparison and current documentation checks.
- Use `critic` to review whether a proposed design is still too custom or too expensive to maintain.
- Use the built-in `build` agent only when the user asks for actual implementation.
- Use the built-in `plan` agent or `architect` for design-only work.

## Safety And Cost

- Keep secrets out of repo files. Provider keys and private base URLs belong in OpenCode global config, environment variables, or secure local files.
- Ask before file edits, shell commands with side effects, network-heavy MCPs, or external-directory access.
- Prefer disabled-by-default MCP examples in project config; enable only the server needed for the current task.

## Deliverable Rule

When making architecture changes, keep the result in docs and OpenCode-native config first. A good result should explain which OpenCode feature owns each capability and what, if anything, remains custom.

## HCC Migration Constraints

- `C:\Users\lijiayin\Desktop\projects\hcc-causal-agent-prototype` is a read-only migration source. Agents may inspect it and copy design ideas, but must not modify, format, delete, commit, or generate files inside that project.
- Random Forest prediction and SHAP explanation must run as deterministic tools. They are external domain computations, not model-generated prose.
- Agents must not independently generate prediction probabilities, SHAP values, medical evidence, or citations. Those values must come from approved deterministic tools or traceable evidence sources.
- Medical reports may use only evidence allowed by `EvidenceLedger` and `GatePolicy`. Unsupported or denied claims must be surfaced as gaps or limitations, not conclusions.
- Long-term Memory writes must follow a proposal and approval path. Direct case-memory writes are not allowed for migrated HCC flows.
- Node.js, Next.js, and `node_modules` are JavaScript application/runtime dependencies. They are not neural networks and must not be described or treated as model weights.
- Do not migrate the old Vercel AI SDK Agent loop yet. Keep it as a legacy reference until a later, explicit milestone asks for runtime replacement.
- Each phase must complete one clear milestone only. Do not combine documentation, adapter implementation, runtime replacement, model migration, and evaluation expansion in one step unless explicitly requested.
- Do not create Git commits unless the user explicitly requests a commit.
- Do not damage or narrow DeepReason's existing general-purpose capabilities in order to migrate HCC. HCC should remain a domain layer on top of the framework, not a replacement for the framework.
