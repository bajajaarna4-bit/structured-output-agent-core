"""Self-contained interactive Web UI for the Structured Output Agent Studio."""

STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Structured Output Agent Studio</title>
  <style>
    :root {
      --bg: #0b0f19;
      --panel: #111827;
      --panel-2: #1f2937;
      --border: #283548;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --green: #10b981;
      --red: #ef4444;
      --amber: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: rgba(17, 24, 39, 0.9);
      padding: 16px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand h1 {
      margin: 0;
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .badge {
      font-size: 0.72rem;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.14);
      color: var(--green);
      border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .nav-links {
      display: flex;
      gap: 14px;
      font-size: 0.85rem;
    }
    .nav-links a {
      color: var(--muted);
      text-decoration: none;
    }
    .nav-links a:hover { color: var(--text); }
    main {
      max-width: 1200px;
      margin: 24px auto;
      padding: 0 20px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card h2 {
      margin: 0;
      font-size: 0.98rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    label {
      display: block;
      font-size: 0.8rem;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 500;
    }
    select, textarea, input[type="text"] {
      width: 100%;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: inherit;
      font-size: 0.9rem;
    }
    textarea {
      min-height: 135px;
      resize: vertical;
      font-family: var(--mono);
      font-size: 0.82rem;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .actions {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }
    button {
      cursor: pointer;
      border: none;
      border-radius: 8px;
      padding: 10px 16px;
      font-weight: 600;
      font-size: 0.88rem;
      transition: background 0.15s ease;
    }
    .btn-primary {
      background: var(--accent);
      color: white;
    }
    .btn-primary:hover { background: var(--accent-hover); }
    .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-secondary {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
    }
    .btn-secondary:hover { background: #293548; }
    pre {
      margin: 0;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      font-family: var(--mono);
      font-size: 0.8rem;
      overflow-x: auto;
      max-height: 380px;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .status-pill {
      font-size: 0.75rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 6px;
    }
    .status-ok { background: rgba(16,185,129,0.15); color: var(--green); }
    .status-err { background: rgba(239,68,68,0.15); color: var(--red); }
    .status-idle { background: rgba(156,163,175,0.15); color: var(--muted); }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .metric-box {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .metric-val {
      font-size: 1.25rem;
      font-weight: 700;
      color: var(--text);
    }
    .metric-lbl {
      font-size: 0.72rem;
      color: var(--muted);
      margin-top: 2px;
    }
    .full-width {
      grid-column: 1 / -1;
    }
    .hint {
      font-size: 0.78rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Structured Output Agent Studio</h1>
      <span class="badge" id="health-badge">API Online</span>
    </div>
    <div class="nav-links">
      <a href="/docs" target="_blank">Swagger Docs</a>
      <a href="/health" target="_blank">/health</a>
      <a href="/api/info" target="_blank">/api/info</a>
    </div>
  </header>

  <main>
    <section class="card">
      <h2>
        <span>Run Agent</span>
        <button class="btn-secondary" type="button" onclick="loadSample()">Load Sample Input</button>
      </h2>

      <div class="row">
        <div>
          <label for="schema_id">Target Pydantic Schema</label>
          <select id="schema_id" onchange="loadSample()">
            <option value="invoice@v2">invoice@v2 (ExtractedInvoice)</option>
            <option value="ticket@v1">ticket@v1 (SupportTicketTriage)</option>
            <option value="research@v1">research@v1 (ResearchSummary)</option>
          </select>
        </div>
        <div>
          <label for="exec_mode">Execution Mode</label>
          <select id="exec_mode">
            <option value="demo">Demo Mode (MockLLM + Self-Healing Retry)</option>
            <option value="live">Live Provider (Env Configured)</option>
          </select>
        </div>
      </div>

      <div>
        <label for="prompt">Prompt / Unstructured Document</label>
        <textarea id="prompt" placeholder="Enter unstructured text or extraction instructions..."></textarea>
      </div>

      <div class="actions">
        <button class="btn-primary" id="run-btn" onclick="runAgent()">Execute &amp; Enforce Schema</button>
        <span class="hint" id="run-timing"></span>
      </div>
    </section>

    <section class="card">
      <h2>
        <span>Validated Output</span>
        <span class="status-pill status-idle" id="result-status">Idle</span>
      </h2>
      <pre id="output-pre">Click "Execute &amp; Enforce Schema" to run the agent and inspect the strictly validated Pydantic v2 output.</pre>
    </section>

    <section class="card full-width">
      <h2>
        <span>Validation Failure &amp; Retry Analytics</span>
        <button class="btn-secondary" type="button" onclick="refreshAnalytics()">Refresh</button>
      </h2>
      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-val" id="m-recovery">—</div>
          <div class="metric-lbl">Retry Recovery Rate</div>
        </div>
        <div class="metric-box">
          <div class="metric-val" id="m-top-field">—</div>
          <div class="metric-lbl">Top Failing Field</div>
        </div>
        <div class="metric-box">
          <div class="metric-val" id="m-top-error">—</div>
          <div class="metric-lbl">Top Error Type</div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const SAMPLES = {
      "invoice@v2": "Extract invoice INV-2024-001 from Acme Systems Inc. (US-TAX-98765, billing@acmesystems.com). Line item: 2x Cloud Compute Cluster at $500.00 each ($1000.00). Tax 10% ($100.00), Total $1100.00, Net 30.",
      "ticket@v1": "Customer CUST-8821 (Ticket TCK-10492) reports unauthorized API token activity in production gateway logs. Customer is very frustrated. Escalate immediately to tier 3.",
      "research@v1": "Summarize study RES-AI2026 on LLM Reliability: strict Pydantic v2 validation eliminates downstream type errors and error-aware reflection resolves over 90% of failures."
    };

    function loadSample() {
      const schema = document.getElementById("schema_id").value;
      document.getElementById("prompt").value = SAMPLES[schema] || "";
    }

    async function runAgent() {
      const btn = document.getElementById("run-btn");
      const statusEl = document.getElementById("result-status");
      const outEl = document.getElementById("output-pre");
      const timingEl = document.getElementById("run-timing");

      const schemaId = document.getElementById("schema_id").value;
      const prompt = document.getElementById("prompt").value.trim();
      const demoMode = document.getElementById("exec_mode").value === "demo";

      if (!prompt) {
        alert("Please enter a prompt.");
        return;
      }

      btn.disabled = true;
      statusEl.className = "status-pill status-idle";
      statusEl.textContent = "Running...";
      timingEl.textContent = "";

      const t0 = performance.now();
      try {
        const res = await fetch("/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, schema_id: schemaId, demo_mode: demoMode })
        });
        const data = await res.json();
        const ms = Math.round(performance.now() - t0);
        timingEl.textContent = `Completed in ${ms} ms`;

        if (res.ok) {
          statusEl.className = "status-pill status-ok";
          statusEl.textContent = `HTTP ${res.status} Validated`;
        } else {
          statusEl.className = "status-pill status-err";
          statusEl.textContent = `HTTP ${res.status} Error`;
        }
        outEl.textContent = JSON.stringify(data, null, 2);
        await refreshAnalytics();
      } catch (err) {
        statusEl.className = "status-pill status-err";
        statusEl.textContent = "Network Error";
        outEl.textContent = String(err);
      } finally {
        btn.disabled = false;
      }
    }

    async function refreshAnalytics() {
      try {
        const res = await fetch("/failures");
        if (!res.ok) return;
        const data = await res.json();
        document.getElementById("m-recovery").textContent = `${data.retry_success_rate}%`;
        document.getElementById("m-top-field").textContent =
          data.top_failing_fields.length ? `${data.top_failing_fields[0][0]} (${data.top_failing_fields[0][1]})` : "None";
        document.getElementById("m-top-error").textContent =
          data.top_error_types.length ? `${data.top_error_types[0][0]} (${data.top_error_types[0][1]})` : "None";
      } catch (_) {}
    }

    loadSample();
    refreshAnalytics();
  </script>
</body>
</html>
"""
