# NEXUS Orchestrator

**NEXUS Orchestrator** is a production-grade, security-first Multi-Tool Orchestration Agent platform that coordinates complex, parallel, multi-tool workflows with capability-based routing, zero-trust credential isolation, distributed conflict resolution, and a futuristic 60fps Mission Control UI.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React 18 + React Flow Cockpit"] <-->|"REST /api/v1 & WS"| GW["FastAPI Security Gateway"]
    GW -->|"Auth / RBAC+ABAC / Rate Limit"| CORE["Planner & Parallel DAG Engine"]
    CORE -->|"Capability Request"| ROUTER["Capability Router (EMA + Strategies)"]
    ROUTER --> REG["Dynamic Tool Registry & Adapters"]
    CORE --> CONF["Locks / Deadlock / Voting / Saga"]
    CORE --> VAULT["AES-256-GCM Vault & SHA-256 Audit Chain"]
```

For full architectural details, see [ARCHITECTURE.md](./ARCHITECTURE.md), [DECISIONS.md](./DECISIONS.md), [THREAT_MODEL.md](./THREAT_MODEL.md), and [SECURITY.md](./SECURITY.md).

---

## Quick Start (< 5 Minutes)

### 1. Local Development (`make dev`)
```bash
# 1. Seed the database (creates demo users, roles, policies, 12 tools, and demo workflow)
python -m backend.app.db.seed

# 2. Start Backend & Frontend
make dev
```
- **Frontend Mission Control**: `http://localhost:3000`
- **Backend OpenAPI Docs**: `http://localhost:8000/api/v1/docs`
- **Demo Credentials**: `admin@nexus.local` / `NexusAdmin2026!`

### 2. Docker Compose (PostgreSQL + Redis + Backend + Frontend)
```bash
docker-compose up --build
```

---

## Key Capabilities

1. **Zero-Trust Security**:
   - PBKDF2-SHA256 (600k iterations) password hashing, short-lived JWTs, rotating refresh tokens with reuse detection, hashed API keys, and RFC 6238 TOTP MFA.
   - Deny-by-default RBAC/ABAC Policy Engine (`DENY > ALLOW`).
   - Ephemeral single-use scoped tool credentials; LLMs never see raw secrets.
   - AES-256-GCM envelope-encrypted Secrets Vault with master key rotation.
   - Prompt-injection output sanitization (`data_only=True`) and SSRF protection.
   - Tamper-evident SHA-256 hash-chained `AuditLog` verified via `GET /api/v1/audit/verify`.
2. **Dynamic Tool Registry & Adapters**:
   - Runtime registration, SemVer resolution, rollback, and deprecation without restart.
   - Adapters: Python Function, HTTP/REST (with OpenAPI import & SSRF guard), MCP Client, Subprocess Sandbox, and Sub-Agent delegation.
   - Circuit breakers (`CLOSED`/`OPEN`/`HALF_OPEN`) and offline TF-IDF semantic capability search.
3. **Capability-Based Router**:
   - Planners emit abstract capabilities (e.g., `web.search`, `db.query`), never concrete tool names.
   - Strategies: `best_score`, `cheapest`, `fastest`, `redundancy`, `canary`.
   - EMA learning loop with cold-start handling.
4. **Parallel Execution & Conflict Resolution**:
   - Topological concurrent DAG execution with global + per-tool bulkheads, exponential backoff + jitter, idempotency keys, and checkpoints after every node.
   - Human-in-the-loop approval gates with approver separation.
   - Distributed locks with monotonic fencing tokens, wait-for graph deadlock detection, 3-way write merge, reliability-weighted voting + LLM judge, and Saga reverse-order compensations.

---

## Extension Guide: Adding a New Tool

Register a tool at runtime via `POST /api/v1/tools` (or in `PythonFunctionAdapter`):
```json
{
  "id": "custom_sentiment_analyzer",
  "name": "Sentiment Analyzer",
  "version": "1.0.0",
  "description": "Analyzes customer review sentiment",
  "capabilities": ["nlp.sentiment"],
  "adapter_type": "python",
  "risk_level": "low",
  "input_schema": {
    "type": "object",
    "properties": { "text": { "type": "string" } },
    "required": ["text"]
  }
}
```

---

## Running Tests & Static Checks
```bash
# Run full backend test suite (unit, integration, property-based, security, E2E demo)
python -m pytest backend/app/tests/ -v

# Lint & Typecheck
ruff check backend/app/
mypy backend/app/ --ignore-missing-imports
```
