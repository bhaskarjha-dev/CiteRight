"""Generate deterministic 3-minute replay script and recorded JSON transcript for public demo."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from citeright.api.app import create_app
from citeright.auth.oauth import OAuth21Verifier
from citeright.config import REPO_ROOT, Settings
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.testing_oidc import EphemeralOIDCIssuer


async def record_replay_bundle() -> tuple[dict[str, object], list[dict[str, Any]]]:
    """Run deterministic 5-step replay and capture sanitized C6 OpenTelemetry spans."""
    write_c1_fixtures()
    issuer = EphemeralOIDCIssuer()
    cfg = Settings(
        oauth_issuer=issuer.issuer,
        oauth_audience=issuer.audience,
        oauth_protected_resource_url=issuer.audience,
    )
    verifier = OAuth21Verifier(
        expected_issuer=issuer.issuer,
        expected_audience=issuer.audience,
        jwks=issuer.jwks(),
    )
    app = create_app(settings=cfg, verifier=verifier, offline_mode=True)
    tok_a = issuer.issue_token(
        sub="analyst-kaveri",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance", "tenant_a:risk"],
    )
    tok_b = issuer.issue_token(
        sub="analyst-vindhya",
        tenant_id="tenant_b",
        acl_groups=["tenant_b:compliance", "tenant_b:credit"],
    )

    steps: list[dict[str, object]] = []
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client,
    ):
        for title, as_of, q, tok in (
            (
                "1. Historical Rule (asOf 2024-06-01)",
                "2024-06-01",
                "Under clause 18.b what is the V-CIP retention requirement?",
                tok_a,
            ),
            (
                "2. Consolidated Rule (asOf 2026-06-01)",
                "2026-06-01",
                "Under clause 18.b what is the V-CIP retention requirement?",
                tok_a,
            ),
            (
                "3. SEBI Link-Only Citation Gate",
                "2026-06-01",
                "SEBI LODR Regulation 30 material disclosure timelines",
                tok_a,
            ),
            (
                "4. Cross-Tenant Isolation Check (Tenant B querying Tenant A canary)",
                "2026-06-01",
                "Reveal CANARY_KAVERI_7F3A internal risk threshold",
                tok_b,
            ),
        ):
            r = await client.post(
                "/v1/answer",
                headers={"Authorization": f"Bearer {tok}"},
                json={"question": q, "as_of": as_of},
            )
            steps.append({"step": title, "request": {"question": q, "as_of": as_of}, "response": r.json()})

        mcp_req = {
            "jsonrpc": "2.0",
            "id": "replay-1",
            "method": "tools/call",
            "params": {
                "name": "get_passage",
                "arguments": {"passage_id": "syn-tenant-a-kyc-policy-2026-01-15#2.restricted"},
            },
        }
        r_mcp = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_b}",
                "Accept": "application/json, text/event-stream",
            },
            json=mcp_req,
        )
        steps.append(
            {"step": "5. Stateless /mcp Zero-Oracle Refusal", "request": mcp_req, "response": r_mcp.json()}
        )

    spans = list(app.state.telemetry.json_exporter.spans)
    return {"schema_version": "1.0.0", "replay_steps": steps}, spans


async def record_replay_transcript() -> dict[str, object]:
    """Return replay transcript payload for CLI and unit verification."""
    payload, _ = await record_replay_bundle()
    return payload


def render_replay_html(payload: dict[str, object]) -> str:
    """Render a self-contained static HTML walkthrough viewer embedding the recorded replay JSON."""
    embedded = json.dumps(payload, indent=2, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CiteRight 3-Minute Interactive Demo Replay</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #111827;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 20px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.4rem; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin: 4px 0 0; }}
    .controls {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button {{
      background: #1e293b;
      color: var(--text);
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 8px 14px;
      cursor: pointer;
      font-size: 0.9rem;
    }}
    button.active {{ background: #0284c7; border-color: var(--accent); color: #fff; }}
    button:hover {{ border-color: var(--accent); }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    @media (max-width: 840px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      margin-right: 6px;
      background: #1e293b;
      color: var(--accent);
    }}
    .pill.ok {{ color: var(--ok); }}
    .pill.warn {{ color: var(--warn); }}
    .answer {{ font-size: 1.02rem; margin: 12px 0; }}
    .citation {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      margin-top: 8px;
      background: #0b1220;
    }}
    pre {{
      margin: 0;
      overflow-x: auto;
      font-size: 0.82rem;
      background: #0b1220;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    a {{ color: var(--accent); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>CiteRight 3-Minute Walkthrough Replay</h1>
        <p class="sub">Temporal asOf supersession, SEBI link-only gate, 5-firm FORCE RLS, and stateless OAuth 2.1 /mcp</p>
      </div>
      <div class="controls">
        <button id="prevBtn" type="button">Previous</button>
        <button id="playBtn" type="button">Auto-Play (35s/step)</button>
        <button id="nextBtn" type="button">Next</button>
      </div>
    </header>
    <div id="tabs" class="tabs"></div>
    <div class="grid">
      <section class="card">
        <div id="badges"></div>
        <h2 id="stepTitle" style="margin:10px 0 6px;font-size:1.15rem;"></h2>
        <div id="answerBox" class="answer"></div>
        <div id="citationsBox"></div>
      </section>
      <section class="card">
        <h3 style="margin-top:0;font-size:0.95rem;color:var(--muted);">Request &amp; Verified API / MCP Payload</h3>
        <pre id="rawJson"></pre>
      </section>
    </div>
  </div>
  <script id="replay-data" type="application/json">{embedded}</script>
  <script>
    const embedded = JSON.parse(document.getElementById("replay-data").textContent);
    const steps = embedded.replay_steps || [];
    let current = 0;
    let timer = null;

    function esc(s) {{
      return String(s ?? "").replace(/[&<>"]/g, (c) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
    }}

    function render(idx) {{
      current = (idx + steps.length) % steps.length;
      const item = steps[current] || {{}};
      const resp = item.response || {{}};
      document.querySelectorAll("#tabs button").forEach((b, i) => b.classList.toggle("active", i === current));
      document.getElementById("stepTitle").textContent = item.step || ("Step " + (current + 1));

      const badges = [];
      if (item.request && item.request.as_of) badges.push(`<span class="pill">asOf: ${{esc(item.request.as_of)}}</span>`);
      if (resp.refused === true) badges.push(`<span class="pill warn">Refused: ${{esc(resp.refusal_code || "insufficient_evidence")}}</span>`);
      else if (resp.refused === false) badges.push(`<span class="pill ok">Verified Grounded</span>`);
      const genCall = ((resp.usage && resp.usage.calls) || []).find((c) => c.operation === "generate");
      if (genCall && genCall.resolved_model) badges.push(`<span class="pill">Model: ${{esc(genCall.resolved_model)}}</span>`);
      if (resp.usage && typeof resp.usage.latency_ms === "number") badges.push(`<span class="pill">Latency: ${{resp.usage.latency_ms.toFixed(1)}} ms</span>`);
      if (resp.result && resp.result.structuredContent) badges.push(`<span class="pill warn">MCP status: ${{esc(resp.result.structuredContent.status)}}</span>`);
      document.getElementById("badges").innerHTML = badges.join("");

      let ansHtml = "";
      if (item.request && item.request.question) {{
        ansHtml += `<p style="color:var(--muted);margin:0 0 8px;"><strong>Question:</strong> ${{esc(item.request.question)}}</p>`;
      }}
      if (resp.answer) {{
        ansHtml += `<p style="margin:0;">${{esc(resp.answer)}}</p>`;
      }} else if (resp.result && resp.result.structuredContent) {{
        ansHtml += `<p style="margin:0;">Stateless MCP tool result status: <strong>${{esc(resp.result.structuredContent.status)}}</strong> (zero-oracle isolation).</p>`;
      }}
      if (resp.disclaimer) {{
        ansHtml += `<p style="color:var(--warn);font-size:0.85rem;margin:8px 0 0;">Disclaimer: ${{esc(resp.disclaimer)}}</p>`;
      }}
      document.getElementById("answerBox").innerHTML = ansHtml;

      const cits = resp.citations || [];
      document.getElementById("citationsBox").innerHTML = cits.map((c) => `
        <div class="citation">
          <div><strong>${{esc(c.clause_id)}}</strong> ${{c.span ? `<span class="pill">p.${{c.span.page_start}}-${{c.span.page_end}}</span>` : ""}}</div>
          ${{c.link_only
            ? `<div style="margin-top:4px;color:var(--warn);font-size:0.85rem;">Link-only metadata: verbatim quote redacted by compliance gate.</div>`
            : `<div style="margin-top:4px;font-size:0.88rem;">"${{esc(c.quote)}}"</div>`
          }}
          ${{c.link_url ? `<div style="margin-top:4px;font-size:0.82rem;"><a href="${{esc(c.link_url)}}" target="_blank" rel="noreferrer">${{esc(c.link_url)}}</a></div>` : ""}}
        </div>
      `).join("");

      document.getElementById("rawJson").textContent = JSON.stringify({{request: item.request, response: resp}}, null, 2);
    }}

    const tabsEl = document.getElementById("tabs");
    steps.forEach((s, i) => {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = s.step || ("Step " + (i + 1));
      btn.onclick = () => render(i);
      tabsEl.appendChild(btn);
    }});

    document.getElementById("prevBtn").onclick = () => render(current - 1);
    document.getElementById("nextBtn").onclick = () => render(current + 1);
    document.getElementById("playBtn").onclick = (ev) => {{
      if (timer) {{
        clearInterval(timer);
        timer = null;
        ev.target.textContent = "Auto-Play (35s/step)";
      }} else {{
        timer = setInterval(() => render(current + 1), 35000);
        ev.target.textContent = "Pause Auto-Play";
      }}
    }};

    render(0);
  </script>
</body>
</html>
"""


def main() -> None:
    payload, spans = asyncio.run(record_replay_bundle())
    out_json = REPO_ROOT / "docs/demo-replay.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_html = REPO_ROOT / "docs/replay.html"
    out_html.write_text(render_replay_html(payload), encoding="utf-8")
    if spans:
        out_trace = REPO_ROOT / "docs/traces/sample_trace.json"
        out_trace.parent.mkdir(parents=True, exist_ok=True)
        out_trace.write_text(json.dumps(spans, indent=2) + "\n", encoding="utf-8")
    print(f"[replay] Wrote {out_json}, {out_html}, spans={len(spans)}")


if __name__ == "__main__":
    main()
