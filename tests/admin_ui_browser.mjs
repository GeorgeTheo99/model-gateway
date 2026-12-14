// Browser regressions for the embedded UI. Uses an isolated in-memory API, never production.
// Run: NODE_PATH=<installed Playwright node_modules> node tests/admin_ui_browser.mjs
// Preview fixtures: node tests/admin_ui_browser.mjs --serve (127.0.0.1:9127).
import assert from "node:assert/strict";
import { readFileSync, mkdirSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";
const require = createRequire(import.meta.url);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(path.join(root, "src/admin.py"), "utf8")
  .split('_ADMIN_HTML = r"""')[1]
  .split('"""')[0];
const now = Math.floor(Date.now() / 1000);
const summary = {
  requests: 3,
  ok: 2,
  errors: 1,
  input_tokens: 1200,
  output_tokens: 300,
  cached_read_tokens: 500,
  cost_usd: 0.032,
  known_cost_requests: 2,
  unknown_cost_requests: 1,
  usage_reported_requests: 3,
  complete_pricing_requests: 2,
  partial_pricing_requests: 0,
  avg_latency_ms: 4600,
};
const model = (name, provider, extra = {}) => ({
  id: name,
  name,
  alias: name + "-alias",
  routable_ids: [name, name + "-alias"],
  provider,
  configured_provider: provider,
  declared_providers: [provider],
  candidate_providers: [provider],
  pool: "",
  desc: "Fixture model",
  locality: provider === "omlx" ? "local" : "cloud",
  tools: null,
  fallback_model: null,
  provider_model_id: "upstream-" + name,
  context: 262144,
  max_output_tokens: 8192,
  thinking: "optional",
  thinking_levels: ["low", "high"],
  thinking_format: "",
  vision: true,
  pricing: provider === "omlx" ? null : { input: 1, output: 2 },
  pricing_status: provider === "omlx" ? "unmetered" : "metered",
  enabled: true,
  available: true,
  provider_ready: true,
  provider_configured: true,
  ...extra,
});
const provider = (id, extra = {}) => ({
  id,
  configured: true,
  enabled_models: 1,
  base_url: "https://" + id + ".example/v1",
  protocol: "openai",
  has_api_key: true,
  ready: true,
  issues: [],
  pool_memberships: [],
  ...extra,
});
const recent = {
  requests: 10,
  failures: 1,
  rate_limits: 0,
  last_status: 200,
  last_request_at: now,
};
const member = (id, position, ready) => ({
  id,
  position,
  role: position === 1 ? "primary" : "secondary",
  configured: true,
  ready,
  active: ready,
  base_url: "https://" + id + ".cloud.databricks.com",
  auth_refresh: "databricks-cli",
  auth_profile: id + "-profile",
  credential_type: "oauth",
  token_state: ready ? "valid" : "expired",
  endpoint_style: "invocations",
  issues: ready ? [] : ["circuit_open"],
  circuit: {
    is_open: !ready,
    consecutive_failures: ready ? 0 : 3,
    last_failure_status: ready ? 0 : 503,
  },
  recent,
});
function fixture() {
  const members = [
    member("ws-primary", 1, false),
    member("ws-backup", 2, true),
  ];
  return {
    status: {
      status: "ok",
      uptime_seconds: 12345,
      pid: 999,
      writes_enabled: true,
      config_path: "/fixture/config.yaml",
      model_info_path: "/fixture/models.json",
      auth: { client_auth_enabled: true, admin_auth_enabled: true },
    },
    providers: [
      provider("omlx", { base_url: "http://localhost:9110/v1" }),
      provider("cloud", {
        api_key_source: "inline",
        warnings: ["inline_api_key"],
      }),
      provider("ws-primary", {
        api_key_source: "file",
        pool_memberships: [{ pool: "claude-routing", position: 1 }],
      }),
      provider("ws-backup", {
        enabled_models: 0,
        pool_memberships: [{ pool: "claude-routing", position: 2 }],
      }),
      provider("unused", { enabled_models: 0 }),
      provider("fireworks", {
        has_api_key: false,
        api_key_source: "missing",
        state: "not_connected",
        ready: false,
      }),
    ],
    models: [
      model("local-model", "omlx", { tools: true }),
      model("cloud-model", "cloud", { vision: false }),
      model("pooled-model", "ws-primary", {
        pool: "claude-routing",
        declared_providers: ["ws-primary", "ws-backup"],
        candidate_providers: ["ws-primary", "ws-backup"],
      }),
      model("unconnected-model", "fireworks", {
        available: false,
        needs_attention: false,
        provider_ready: false,
        provider_state: "not_connected",
        availability_reason: "provider_not_configured",
      }),
    ],
    pools: [
      {
        id: "claude-routing",
        state: "degraded",
        active_member: "ws-backup",
        ready_members: 1,
        models: ["pooled-model"],
        members,
      },
    ],
    requests: [
      {
        id: 1,
        ts: now,
        ts_iso: "2026-01-01T12:00:00",
        model: "local-model",
        provider: "omlx",
        provider_model_id: "upstream-local-model",
        endpoint: "/v1/chat/completions",
        status: 200,
        error: null,
        latency_ms: 4600,
        cost_usd: 0,
        pricing_complete: 1,
        usage_reported: 1,
        is_stream: 0,
        input_tokens: 300,
        output_tokens: 50,
      },
      {
        id: 2,
        ts: now - 20,
        model: "pooled-model",
        provider: "ws-primary",
        status: 200,
        error: "Stream disconnected",
        latency_ms: 74000,
        cost_usd: null,
        pricing_complete: 0,
        is_stream: 1,
      },
      {
        id: 3,
        ts: now - 40,
        model: "cloud-model",
        provider: "cloud",
        status: 200,
        error: null,
        latency_ms: 1200,
        cost_usd: 0.032,
        pricing_complete: 1,
      },
    ],
    consumers: [
      consumer("ha-runtime", "ha", ["profiles:read", "profiles:invoke"]),
      consumer("ha-deployer", "ha", ["profiles:read", "profiles:write"]),
      consumer("myai-runtime", "myai", ["profiles:read", "profiles:invoke"], {
        allow_direct_models: true,
      }),
      consumer("legacy-runtime", "legacy", ["profiles:read", "profiles:invoke"], {
        key_status: "inline",
        key_file: null,
        managed_key_file: false,
      }),
    ],
    profiles: [profileNamespace("ha", 3), profileNamespace("myai", 5)],
    runtime: {
      checked_at: now,
      in_flight: [
        {
          id: 1,
          started_at: now - 12,
          elapsed_ms: 12000,
          endpoint: "/v1/messages",
          model: "cloud-model-alias",
          catalog_model: "cloud-model",
          provider: "cloud",
          provider_model_id: "upstream-cloud-model",
          is_stream: true,
        },
      ],
      local: {
        configured: true,
        reachable: true,
        memory_bytes: 276e9,
        memory_limit_bytes: 522e9,
        models: [
          {
            id: "upstream-local-model",
            catalog_models: ["local-model"],
            loaded: true,
            loading: false,
            size_bytes: 276e9,
            last_access: now - 120,
            pinned: false,
          },
        ],
      },
      media: { configured: false },
    },
    backups: {
      directory: "/fixture/config-backups",
      exists: true,
      retention: 20,
      generations: [
        { file: "config.yaml", count: 4, newest: now - 60, oldest: now - 86400 * 9 },
        { file: "model-info.json", count: 2, newest: now - 3600, oldest: now - 86400 },
      ],
      other: { count: 3, newest: now - 86400 * 30 },
    },
    directory: {
      recommendations: {
        active: { "cloud.chatgpt": "gpt-6.2-sol-chatgpt", "open.text": "glm-5.3-fw" },
        choices: { "open.text": { model: "glm-5.3-fw", provider: "fireworks" } },
        options: { "cloud.chatgpt": ["gpt-6.2-sol-chatgpt"], "open.text": ["glm-5.3-fw", "glm-5.4-or"],
          "cloud.openrouter": ["glm-5.4-or"] },
        routes: { "glm-5.4-or": { provider: "openrouter", pricing: { input: 1, output: 4 }, zdr: true } },
      },
      settings: { sync: "daily", lines: {}, models: [] },
      ranking: ["anthropic", "openai", "openrouter"],
      default_ranking: ["anthropic", "openai", "openrouter"],
      provider_policy: { openrouter: { zero_retention_only: true } },
      providers: [
        { id: "anthropic", display_name: "Anthropic", ready: true },
        { id: "openai", display_name: "OpenAI", ready: false },
        { id: "openrouter", display_name: "OpenRouter", ready: true },
      ],
      loaded: ["claude-opus-5.5", "claude-opus-5.5-or"],
      retired: { "claude-opus-5": "claude-opus-5.5" },
      state: { last_success: "2026-01-01T12:00:00Z", error: null },
      holds: [
        {
          id: "openrouter:google/gemini-x",
          provider: "openrouter",
          model_id: "google/gemini-x",
          kind: "price_change",
          status: "pending",
          previous: { cost: { input: 2, output: 10 } },
          proposed: { cost: { input: 20, output: 100 } },
        },
      ],
      smoke_failures: {
        "claude-fable-5.2-or": { ok: false, error: "No endpoints found matching your data policy" },
      },
      snapshot: { origin: "synced", fetched_at: "2026-01-01T12:00:00Z", models: 559, offered: 496 },
      lines: [
        { line: "anthropic/claude opus", current: "anthropic/claude-opus-5-5", providers: ["anthropic", "openrouter"], followed: true, owner: null },
        { line: "openai/gpt sol", current: "openai/gpt-6.2-sol", providers: ["openrouter"], followed: false, owner: false },
      ],
    },
    directoryModels: [
      {
        provider: "anthropic", model_id: "claude-opus-5-5", canonical: "anthropic/claude-opus-5-5",
        lab: "anthropic", line: "anthropic/claude opus", release_date: "2026-09-22", offered: true,
        current: true, loaded: true,
        row: { name: "claude-opus-5.5", pricing: { input: 4, output: 20 }, context: 1000000 },
      },
      {
        provider: "openrouter", model_id: "openai/gpt-6.2-sol", canonical: "openai/gpt-6.2-sol",
        lab: "openai", line: "openai/gpt sol", release_date: "2026-11-17", offered: true,
        current: true, loaded: false,
        row: { name: "gpt-6.2-sol-or", pricing: { input: 2, output: 10 }, context: 1050000 },
      },
    ],
    bundle: {
      format: 1,
      created_at: "2026-01-01T12:00:00Z",
      files: { "config.yaml": "a", "model-info.json": "b", "consumer-profiles-registry.json": "c" },
      removed: ["auth", "federation", "providers.cloud.api_key"],
      size: 5321,
      downloadable: true,
      credential_urls: [],
    },
    costLimits: [
      {
        id: "google-monthly-40",
        enabled: true,
        provider: "google",
        account: null,
        source: null,
        on_exceeded: "fallback",
        fallback_provider: "openrouter",
        exceeded: false,
        rules: [
          {
            window: "calendar_month",
            limit_usd: 40,
            spent_usd: 0.48,
            remaining_usd: 39.52,
            percent_used: 1.2,
            requests: 17,
            unpriced_requests: 0,
            exceeded: false,
            resets_at: now + 20 * 86400,
            label: "Google $40/mo (fallback to OpenRouter)",
            reset_day: 1,
            timezone: "America/New_York",
          },
        ],
      },
    ],
    alerts: [
      {
        specversion: "1.0",
        id: "test-alert-1",
        type: "com.model-gateway.alert.test",
        subject: "test",
        time: new Date(now * 1000).toISOString(),
        severity: "info",
        title: "Model Gateway: Test Alert",
        description: "Test alert from fixture.",
        acknowledged_at: null,
      },
    ],
  };
}
function consumer(id, name, permissions, extra = {}) {
  return {
    id,
    consumer: name,
    namespaces: [name],
    permissions,
    allow_direct_models: false,
    key_file: "/fixture/secrets/consumers/" + id + ".key",
    key_status: "ok",
    managed_key_file: true,
    ...extra,
  };
}
function profileNamespace(ns, version) {
  const snapshot = (v) => ({
    gateway_version: v,
    registered_at: "2026-01-0" + v + "T12:00:00Z",
    source_revision: ns + "@rev" + v,
    manifest_digest: "digest-" + v,
  });
  return {
    namespace: ns,
    latest: {
      schema_version: 1,
      namespace: ns,
      source_revision: ns + "@rev" + version,
      gateway_version: version,
      registered_at: "2026-01-0" + version + "T12:00:00Z",
      default_profile: ns + "/automatic",
      profiles: [
        {
          id: ns + "/automatic",
          description: "Local automatic route",
          locality: "local_only",
          credential_policy: "gateway_local",
          executable: true,
          protocols: ["openai_chat"],
          routes: { text: "local-model", vision: "local-model" },
          defaults: {},
        },
        {
          id: ns + "/cloud-best",
          locality: "cloud_explicit",
          credential_policy: "consumer_byok",
          executable: false,
          protocols: ["openai_chat"],
          routes: { text: "cloud-model" },
          defaults: {},
        },
      ],
    },
    versions: Array.from({ length: version }, (_, i) => snapshot(version - i)),
  };
}
let fixtureKeys = 0,
  runtimeHits = 0;
const fixtureKey = () => "fixture-generated-key-" + ++fixtureKeys;
let state = fixture(),
  fail = new Set(),
  delays = new Map(),
  writes = [],
  invalidAuth = false;
const day = (offset) => {
  const d = new Date(Date.now() - offset * 86400000);
  return (
    d.getFullYear() +
    "-" +
    String(d.getMonth() + 1).padStart(2, "0") +
    "-" +
    String(d.getDate()).padStart(2, "0")
  );
};
const series = () => ({
  bucket: "day",
  points: [6, 5, 4, 3, 2, 1, 0].map((offset, i) => ({
    t: day(offset),
    requests: i,
    errors: 0,
    cost_usd: i * 0.004,
  })),
  cost_by_model: { "cloud-model": [0, 0, 0, 0.012, 0, 0, 0.02] },
});
const usage = () => ({
  range: { since: now - 7 * 86400, until: null, bucket: "day" },
  summary,
  series: series(),
  by_catalog_model: [
    {
      ...summary,
      model: "cloud-model",
      in_catalog: true,
      locality: "cloud",
      providers: ["cloud"],
      cost_usd: 0.032,
      last_ts: now - 40,
    },
    {
      ...summary,
      model: "local-model",
      in_catalog: true,
      locality: "local",
      providers: ["omlx"],
      requests: 7,
      cost_usd: 0,
      last_ts: now,
    },
    {
      ...summary,
      model: "retired-model",
      in_catalog: false,
      locality: null,
      providers: ["cloud"],
      requests: 1,
      cost_usd: null,
      last_ts: now - 3 * 86400,
    },
  ],
  by_route: state.models.map((m) => ({
    ...summary,
    dim: m.name,
    provider: m.provider,
    provider_model_id: m.provider_model_id,
    route_complete: 1,
  })),
  by_provider: state.providers
    .slice(0, 2)
    .map((p) => ({ ...summary, dim: p.id })),
});
const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  const pathname = url.pathname.replace(/^\/gateway/, "");
  const respond = (code, data) => {
    res.writeHead(code, { "Content-Type": "application/json" });
    res.end(JSON.stringify(data));
  };
  if (pathname === "/admin") {
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end(html);
    return;
  }
  if (pathname === "/health") {
    respond(200, { ok: true });
    return;
  }
  if (!pathname.startsWith("/admin/api/")) {
    respond(404, {});
    return;
  }
  if (req.headers.authorization !== "Bearer fixture-admin" || invalidAuth) {
    respond(401, { detail: "Invalid key" });
    return;
  }
  if (delays.has(pathname))
    await new Promise((resolve) => setTimeout(resolve, delays.get(pathname)));
  if (fail.has(pathname)) {
    respond(503, { error: { message: "Fixture temporarily unavailable" } });
    return;
  }
  let raw = "";
  for await (const chunk of req) raw += chunk;
  const body = raw ? JSON.parse(raw) : undefined;
  if (req.method !== "GET") {
    writes.push({ path: pathname, method: req.method, body });
    if (!state.status.writes_enabled) {
      respond(403, { detail: "Read-only fixture" });
      return;
    }
    if (pathname.endsWith("/validate")) {
      respond(200, { ok: true, status_code: 200, model_count: 3 });
      return;
    }
    if (pathname.endsWith("/discover")) {
      respond(200, {
        status: "verified",
        models: [{ id: "new-upstream", registered: false }],
      });
      return;
    }
    if (pathname.endsWith("/preview")) {
      respond(200, {
        ok: true,
        routable: true,
        route: body.pool
          ? state.pools[0].members.map((m) => ({
              provider: m.id,
              usable: true,
            }))
          : [{ provider: body.provider, usable: true }],
        issues: [],
        clashes: [],
      });
      return;
    }
    if (pathname === "/admin/api/recommendations") {
      const r = state.directory.recommendations;
      for (const [slot, change] of Object.entries(body)) {
        r.choices[slot] = { model: change.model, previous: r.active[slot] };
        r.active[slot] = change.model;
      }
      respond(200, body);
      return;
    }
    if (pathname === "/admin/api/directory/settings") {
      const d = state.directory;
      if (body.lines)
        for (const [line, value] of Object.entries(body.lines)) {
          if (value === null) delete d.settings.lines[line];
          else d.settings.lines[line] = value;
          const row = d.lines.find((l) => l.line === line);
          if (row) {
            row.owner = value;
            row.followed = value === null ? row.line.startsWith("anthropic") : value;
          }
        }
      if (body.models) d.settings.models = body.models;
      if (body.provider_preference)
        d.ranking = body.provider_preference.length ? body.provider_preference : d.default_ranking;
      if (body.provider_policy) d.provider_policy = body.provider_policy;
      respond(200, { settings: d.settings, catalogs: "regenerated" });
      return;
    }
    if (pathname === "/admin/api/directory/sync") {
      respond(200, { error: null, changed: false });
      return;
    }
    if (pathname.startsWith("/admin/api/directory/holds/")) {
      state.directory.holds = [];
      respond(200, { hold: { status: body.approve ? "approved" : "rejected" } });
      return;
    }
    if (pathname.startsWith("/admin/api/providers/")) {
      const id = decodeURIComponent(pathname.split("/").at(-1));
      const found = state.providers.find((p) => p.id === id);
      if (req.method === "DELETE")
        state.providers = state.providers.filter((p) => p.id !== id);
      else if (found)
        Object.assign(found, {
          base_url: body.base_url,
          protocol: body.protocol,
        });
      else state.providers.push(provider(id, body));
      respond(200, { id, reloaded: true });
      return;
    }
    if (pathname.startsWith("/admin/api/models/")) {
      respond(200, { name: pathname.split("/").at(-1), reloaded: true });
      return;
    }
    if (pathname.startsWith("/admin/api/cost-limits/")) {
      const id = decodeURIComponent(pathname.slice("/admin/api/cost-limits/".length));
      if (req.method === "DELETE") {
        state.costLimits = state.costLimits.filter((c) => c.id !== id);
        respond(200, { deleted: id, reloaded: true });
        return;
      }
      const r0 = (body.rules || [])[0] || { window: "calendar_month", limit_usd: 100 };
      const saved = {
        id,
        enabled: body.enabled !== false,
        provider: body.provider || null,
        providers: body.providers || null,
        account: body.account || null,
        source: body.source || null,
        on_exceeded: body.on_exceeded || "block",
        fallback_provider: body.fallback_provider || null,
        exceeded: false,
        rules: [{ ...r0, spent_usd: 0, remaining_usd: r0.limit_usd, percent_used: 0, requests: 0, unpriced_requests: 0, exceeded: false }],
      };
      state.costLimits = state.costLimits.filter((c) => c.id !== id).concat([saved]);
      respond(200, { cost_limit: saved, reloaded: true });
      return;
    }
    if (pathname === "/admin/api/alerts/test") {
      state.alerts.unshift({
        specversion: "1.0",
        id: "test-alert-" + (state.alerts.length + 1),
        type: "com.model-gateway.alert.test",
        subject: "test",
        time: new Date().toISOString(),
        severity: "info",
        title: "Model Gateway: Test Alert",
        description: "Test alert sent.",
        acknowledged_at: null,
      });
      respond(200, { sent: true });
      return;
    }
    const ackMatch = pathname.match(/^\/admin\/api\/alerts\/(.+)\/ack$/);
    if (ackMatch) {
      const id = decodeURIComponent(ackMatch[1]);
      const item = state.alerts.find((a) => a.id === id);
      if (item) item.acknowledged_at = now;
      respond(200, { acknowledged: id });
      return;
    }
    if (pathname === "/admin/api/consumers") {
      const id = body.consumer + "-" + body.role;
      if (state.consumers.some((c) => c.id === id)) {
        respond(200, { ...state.consumers.find((c) => c.id === id), status: "unchanged" });
        return;
      }
      const row = consumer(
        id,
        body.consumer,
        {
          runtime: ["profiles:read", "profiles:invoke"],
          deployer: ["profiles:read", "profiles:write"],
          manager: ["providers:manage", "models:register"],
        }[body.role],
        {
          namespaces: body.namespaces || [body.consumer],
          allow_direct_models: body.allow_direct_models,
          ...(body.providers ? { providers: body.providers } : {}),
        },
      );
      state.consumers.push(row);
      respond(200, { ...row, status: "created", enables_client_auth: false, key: fixtureKey() });
      return;
    }
    const consumerMatch = pathname.match(/^\/admin\/api\/consumers\/([^/]+)(\/rotate)?$/);
    if (consumerMatch) {
      const id = decodeURIComponent(consumerMatch[1]),
        row = state.consumers.find((c) => c.id === id);
      if (!row) {
        respond(404, { error: { message: "consumer credential not found" } });
        return;
      }
      if (body?.confirm !== id) {
        respond(428, { error: { message: "Confirm by sending the credential id as 'confirm'" } });
        return;
      }
      if (consumerMatch[2]) {
        respond(200, { ...row, status: "rotated", key: fixtureKey() });
        return;
      }
      state.consumers = state.consumers.filter((c) => c.id !== id);
      respond(200, { ...row, status: "revoked", key_file_deleted: true });
      return;
    }
  }
  if (pathname === "/admin/api/status") {
    respond(200, state.status);
    return;
  }
  if (pathname === "/admin/api/providers") {
    respond(200, { providers: state.providers });
    return;
  }
  if (pathname === "/admin/api/models") {
    respond(200, { models: state.models });
    return;
  }
  if (pathname === "/admin/api/config/validation") {
    respond(200, { ok: true, issues: [] });
    return;
  }
  if (pathname === "/admin/api/presets") {
    respond(200, { auto_models: {}, model_presets: {}, routing_profiles: {} });
    return;
  }
  if (pathname === "/admin/api/workspace-pools") {
    respond(200, {
      pools: state.pools,
      standalone_providers: state.providers
        .filter((p) => !p.pool_memberships.length)
        .map((p) => ({ ...p, recent })),
      summary: { pools: state.pools.length },
    });
    return;
  }
  if (pathname === "/admin/api/requests") {
    respond(200, { requests: state.requests });
    return;
  }
  if (pathname === "/admin/api/usage") {
    respond(200, usage());
    return;
  }
  if (pathname === "/admin/api/cost-limits") {
    respond(200, { cost_limits: state.costLimits });
    return;
  }
  if (pathname === "/admin/api/alerts") {
    respond(200, { alerts: state.alerts });
    return;
  }
  if (pathname === "/admin/api/runtime") {
    runtimeHits++;
    respond(200, state.runtime);
    return;
  }
  if (pathname === "/admin/api/consumers") {
    respond(200, {
      consumers: state.consumers,
      roles: {
        runtime: ["profiles:read", "profiles:invoke"],
        deployer: ["profiles:read", "profiles:write"],
        manager: ["providers:manage", "models:register"],
      },
    });
    return;
  }
  if (pathname === "/admin/api/profiles") {
    respond(200, { namespaces: state.profiles });
    return;
  }
  if (pathname === "/admin/api/backups") {
    respond(200, state.backups);
    return;
  }
  if (pathname === "/admin/api/directory") {
    respond(200, state.directory);
    return;
  }
  if (pathname === "/admin/api/directory/models") {
    const q = (url.searchParams.get("q") || "").toLowerCase();
    const models = state.directoryModels.filter(
      (m) => !q || (m.model_id + " " + m.line).toLowerCase().includes(q),
    );
    respond(200, { total: models.length, offset: 0, models });
    return;
  }
  if (pathname === "/admin/api/bundle/manifest") {
    respond(200, state.bundle);
    return;
  }
  if (pathname === "/admin/api/bundle") {
    res.writeHead(200, {
      "Content-Type": "application/gzip",
      "Content-Disposition": 'attachment; filename="model-gateway-bundle-fixture.tar.gz"',
    });
    res.end(Buffer.from("fixture bundle"));
    return;
  }
  const match = pathname.match(
    /^\/admin\/api\/(models|providers)\/([^/]+)\/stats$/,
  );
  if (match) {
    const id = decodeURIComponent(match[2]),
      kind = match[1] === "models" ? "model" : "provider";
    respond(200, {
      [kind]: state[match[1]].find((m) => (m.name || m.id) === id) || null,
      routable_ids: [id, id + "-alias"],
      usage: summary,
      series: series(),
      recent: state.requests,
    });
    return;
  }
  const requestMatch = pathname.match(/^\/admin\/api\/requests\/(\d+)$/);
  if (requestMatch) {
    respond(200, {
      request: state.requests.find((r) => r.id === Number(requestMatch[1])),
    });
    return;
  }
  respond(404, {});
});
await new Promise((resolve) =>
  server.listen(
    process.argv.includes("--serve") ? 9127 : 0,
    "127.0.0.1",
    resolve,
  ),
);
const base = "http://127.0.0.1:" + server.address().port;
if (process.argv.includes("--serve")) {
  console.log(
    "Isolated admin UI fixture: " +
      base +
      "/admin (key: fixture-admin, no production data)",
  );
  process.on("SIGTERM", () => server.close(() => process.exit(0)));
} else {
  let browser;
  try {
    const { chromium } = require("playwright");
    browser = await chromium.launch({ headless: true });
    const context = await browser.newContext({
        viewport: { width: 1440, height: 1000 },
      }),
      page = await context.newPage(),
      errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const click = async (selector) => {
      await page.locator(selector).first().click();
      if (selector.includes("data-open-"))
        await page.waitForFunction(
          () => !document.querySelector("#drawerBody .loading-bar"),
        );
      if (/^#(save|preview|validate|discover|delete)/.test(selector))
        await page
          .locator(selector)
          .waitFor({ state: "visible" })
          .then(() =>
            page.waitForFunction(
              (id) => !document.querySelector(id).disabled,
              selector,
            ),
          );
    };
    const refresh = async () => {
      await click("#refreshBtn");
      await page.waitForFunction(
        () => !document.getElementById("refreshBtn").disabled,
      );
    };
    const nav = async (tab) => {
      await click('[data-tab="' + tab + '"]');
    };
    await page.goto(base + "/admin");
    await page.fill("#adminKey", "fixture-admin");
    await click("#unlockBtn");
    await page.waitForFunction(
      () =>
        !document.getElementById("refreshBtn").disabled &&
        document.getElementById("modelsMeta").textContent === "4 of 4 models",
    );
    assert(await page.locator("#panel-overview").isVisible());
    assert.equal(
      await page.locator(".nav [aria-selected=true]").innerText(),
      "Overview",
    );
    assert.equal(
      await page
        .locator(".stat .detail")
        .first()
        .evaluate((el) => getComputedStyle(el).paddingTop),
      "0px",
    );
    // Running now: requests in flight and what is in local memory.
    await page.waitForFunction(() =>
      document.getElementById("runtimeMeta").textContent.startsWith("Live"),
    );
    assert.match(
      await page.locator("#inFlight").innerText(),
      /cloud-model[\s\S]*cloud · streaming · \/v1\/messages[\s\S]*12\.0 s/,
    );
    assert.match(
      await page.locator("#loadedModels").innerText(),
      /local-model[\s\S]*oMLX · 276 GB · last used 2 min ago[\s\S]*In memory/,
    );
    assert.match(
      await page.locator("#localMemory").innerText(),
      /276 GB of 522 GB/,
    );
    assert.match(
      await page.locator("#overviewTop").innerText(),
      /cloud-model[\s\S]*\$0\.032[\s\S]*100%/,
    );
    assert.match(
      await page.locator("#overviewChart").innerText(),
      /Total \$0\.084/,
    );
    // Live status keeps polling after a quick round-trip through another tab.
    await nav("usage");
    await nav("overview");
    const hits = runtimeHits;
    await page.waitForTimeout(5600);
    assert(runtimeHits > hits, "Running now stopped refreshing");
    // Optional, never-connected providers are not configuration problems.
    const attention = await page.locator("#attention").innerText();
    assert.doesNotMatch(attention, /fireworks|unconnected-model/);
    await nav("connections");
    assert.equal(await page.locator("#providers tbody tr").count(), 6);
    assert.match(
      await page
        .locator('#providers tr:has([data-open-provider="fireworks"])')
        .innerText(),
      /Not connected/,
    );
    assert.doesNotMatch(
      await page
        .locator('#providers tr:has([data-open-provider="fireworks"])')
        .innerText(),
      /Needs configuration/,
    );
    await click("#routingGroups > summary");
    assert(
      await page
        .getByText("Primary skipped; backup preferred", { exact: true })
        .isVisible(),
    );
    assert.equal(
      await page.locator("#workspaceList .workspace-row").count(),
      2,
    );
    assert.equal(
      await page
        .locator('[data-copy-command="model-gateway workspace repair"]')
        .count(),
      1,
    );
    await click('#providers [data-open-provider="cloud"]');
    const cloudDetail = await page.locator("#drawerBody").innerText();
    assert.match(cloudDetail, /inline in config\.yaml/);
    assert.match(cloudDetail, /model-gateway secrets migrate/);
    await click("[data-close-detail]");
    await click('#providers [data-open-provider="ws-primary"]');
    const fileDetail = await page.locator("#drawerBody").innerText();
    assert.match(fileDetail, /private key file/);
    assert.doesNotMatch(fileDetail, /secrets migrate/);
    await click("[data-close-detail]");
    await click('#providers [data-open-provider="ws-backup"]');
    assert.match(await page.locator("#drawerBody").innerText(), /pooled-model/);
    await click("[data-close-detail]");
    await nav("models");
    await page.fill("#modelFilter", "zz-no-match");
    assert.match(
      await page.locator("#models tbody").innerText(),
      /No models match/,
    );
    await page.fill("#modelFilter", "");
    await page.selectOption("#modelCapability", "tools");
    assert.equal(await page.locator("#models tbody tr").count(), 1);
    await page.selectOption("#modelCapability", "");
    assert.match(
      await page.locator('#models tr:has([data-open-model="local-model"])').innerText(),
      /In memory[\s\S]*just now[\s\S]*7[\s\S]*Local/,
    );
    await page.selectOption("#modelUsed", "unused");
    assert.equal(await page.locator("#models tbody tr").count(), 2);
    await page.selectOption("#modelUsed", "");
    await page.selectOption("#modelSort", "cost");
    assert.equal(
      await page.locator("#models tbody tr [data-open-model]").first().innerText(),
      "cloud-model",
    );
    await page.selectOption("#modelSort", "");
    await click('#models [data-open-model="cloud-model"]');
    assert.match(
      await page.locator("#modelUsage").innerText(),
      /Last 7 days[\s\S]*Known cost per day/,
    );
    await click('[data-model-window="30d"]');
    await page.waitForFunction(() =>
      document.getElementById("modelUsage")?.textContent.includes("Last 30 days"),
    );
    assert.equal(
      await page.locator(":focus").getAttribute("data-model-window"),
      "30d",
    );
    assert.match(
      await page.locator("#drawerBody").innerText(),
      /Text only: each image is replaced with a note/,
    );
    assert(await page.locator("#appChrome").evaluate((el) => el.inert));
    await click('#drawer [data-open-provider="cloud"]');
    assert.equal(
      await page.locator(":focus").getAttribute("id"),
      "drawer",
      "Nested detail transition lost focus",
    );
    await page.keyboard.press("Escape");
    assert(!(await page.locator("#appChrome").evaluate((el) => el.inert)));
    assert.equal(
      await page.locator(":focus").getAttribute("id"),
      "tab-connections",
      "Focus returned to a hidden model row",
    );
    await nav("models");
    await click('#models [data-open-model="pooled-model"]');
    await click('[data-edit-model="pooled-model"]');
    assert.equal(await page.inputValue("#mPool"), "claude-routing");
    assert(await page.locator("#mPool").isDisabled());
    await click("#previewModelBtn");
    await page.waitForFunction(() =>
      document.getElementById("mMsg").textContent.includes("Preview complete"),
    );
    assert.equal(writes.at(-1).body.pool, "claude-routing");
    await click("#saveModelBtn");
    await page.waitForFunction(() =>
      document
        .getElementById("mMsg")
        .textContent.includes("Saved and activated"),
    );
    assert(!Object.hasOwn(writes.at(-1).body, "pool"));
    await click("[data-cancel-model]");
    await nav("connections");
    await click('#providers [data-open-provider="cloud"]');
    await click('[data-edit-provider="cloud"]');
    await page.fill("#pApiKey", "unsaved-private-key");
    await page.fill("#pBaseUrl", "https://unsaved.invalid");
    await click('#providers [data-open-provider="omlx"]');
    await click('[data-edit-provider="omlx"]');
    assert.equal(await page.inputValue("#pApiKey"), "");
    assert.equal(
      await page.inputValue("#pBaseUrl"),
      "http://localhost:9110/v1",
    );
    await click("#saveProviderBtn");
    await page.waitForFunction(() =>
      document
        .getElementById("pMsg")
        .textContent.includes("Saved and activated"),
    );
    assert.equal(writes.at(-1).body.base_url, "http://localhost:9110/v1");
    assert(!Object.hasOwn(writes.at(-1).body, "api_key"));
    await click("#validateProviderBtn");
    await page.waitForFunction(() =>
      document
        .getElementById("pMsg")
        .textContent.includes("Inference was not tested"),
    );
    assert.match(
      await page.locator("#providers").innerText(),
      /Inventory accessible/,
    );
    await click("#discoverBtn");
    await page.waitForSelector("#discoverPanel:not(.hidden)");
    await click("[data-register-discovered]");
    assert.equal(await page.inputValue("#mContext"), "");
    assert.equal(await page.inputValue("#mPricing"), "");
    assert.equal(await page.inputValue("#mDesc"), "");
    await click("[data-cancel-model]");
    await nav("activity");
    await page.selectOption("#requestOutcome", "failed");
    assert.equal(await page.locator("#recentReq tbody tr").count(), 1);
    await click("#recentReq [data-open-request]");
    assert.match(
      await page.locator("#drawerBody").innerText(),
      /Failover \/ attempt chain[\s\S]*Not recorded/,
    );
    await click("[data-close-detail]");
    await page.selectOption("#requestOutcome", "");
    assert.match(
      await page.locator("#recentReq tbody tr").first().innerText(),
      /just now[\s\S]*local-model[\s\S]*300 \/ 50[\s\S]*Local/,
    );
    await nav("usage");
    await click('[data-w="30d"]');
    await page.waitForFunction(() =>
      document
        .getElementById("usageRange")
        .textContent.startsWith("Last 30 days ("),
    );
    assert.match(await page.locator("#panel-usage").innerText(), /4.6 s/);
    assert.match(
      await page.locator("#usageByModel tbody tr").first().innerText(),
      /cloud-model[\s\S]*cloud · cloud[\s\S]*\$0\.032[\s\S]*100%/,
    );
    assert.match(
      await page.locator("#usageByModel").innerText(),
      /retired-model[\s\S]*not in the catalog/,
    );
    await click('[data-sort="requests"]');
    assert.equal(
      await page.locator("#usageByModel tbody tr").first().locator("td").first().innerText().then((t) => t.split("\n")[0]),
      "local-model",
    );
    assert.equal(
      await page.locator('#usageByModel th[aria-sort="descending"]').innerText(),
      "Requests",
    );
    await page.selectOption("#chartModel", "cloud-model");
    assert.match(
      await page.locator("#usageChart").innerText(),
      /cloud-model · Total \$0\.032/,
    );
    await page.fill("#customDays", "14");
    await click('#customWindow [type="submit"]');
    await page.waitForFunction(() =>
      document.getElementById("usageRange").textContent.startsWith("Last 14 days ("),
    );
    assert.equal(
      await page.locator("#winSeg [aria-pressed=true]").count(),
      0,
    );
    await nav("consumers");
    assert.equal(await page.locator("#consumers tbody tr").count(), 4);
    assert.equal(
      await page.locator('[data-rotate-consumer="legacy-runtime"]').count(),
      0,
    );
    assert.equal(
      await page.locator('[data-revoke-consumer="legacy-runtime"]').count(),
      1,
    );
    assert.match(
      await page.locator("#consumers tbody").innerText(),
      /myai-runtime[\s\S]*runtime[\s\S]*direct models[\s\S]*Ready/,
    );
    const profilesText = await page.locator("#profiles").innerText();
    assert.match(profilesText, /ha\s*v3[\s\S]*ha-runtime, ha-deployer/);
    assert.match(profilesText, /myai\s*v5[\s\S]*Not executable/);
    assert.match(profilesText, /Version history \(5\)/);
    assert(await page.locator("#newKeyPanel").isHidden());
    assert(await page.locator("#consumerConfirm").isHidden());
    await click("[data-add-consumer]");
    await page.fill("#cConsumer", "lab");
    await page.selectOption("#cRole", "deployer");
    await click("#saveConsumerBtn");
    await page.waitForSelector("#newKeyPanel:not([hidden])");
    assert.match(await page.inputValue("#newKeyValue"), /^fixture-generated-key-/);
    assert.deepEqual(writes.at(-1).body, {
      consumer: "lab",
      role: "deployer",
      namespaces: null,
      allow_direct_models: false,
    });
    assert.equal(await page.locator("#consumers tbody tr").count(), 5);
    await click("#dismissNewKeyBtn");
    assert(await page.locator("#newKeyPanel").isHidden());
    assert.equal(await page.inputValue("#newKeyValue"), "");
    await click("[data-add-consumer]");
    assert.equal(await page.inputValue("#cProviders"), "");
    await page.fill("#cConsumer", "hs");
    await page.selectOption("#cRole", "manager");
    await page.fill("#cProviders", " fireworks , ");
    await click("#saveConsumerBtn");
    await page.waitForSelector("#newKeyPanel:not([hidden])");
    assert.deepEqual(writes.at(-1).body, {
      consumer: "hs",
      role: "manager",
      namespaces: null,
      allow_direct_models: false,
      providers: ["fireworks"],
    });
    assert.match(
      await page.locator("#consumers").innerText(),
      /hs-manager[\s\S]*manager[\s\S]*providers fireworks/,
    );
    await click("#dismissNewKeyBtn");
    await click('[data-rotate-consumer="ha-runtime"]');
    assert.match(
      await page.locator("#consumerConfirmWarn").innerText(),
      /stops working immediately[\s\S]*live model traffic/,
    );
    const writesBefore = writes.length;
    await page.fill("#cConfirm", "ha-deployer");
    await click("#confirmConsumerBtn");
    await page.waitForFunction(() =>
      document.getElementById("ccMsg").textContent.includes("exactly"),
    );
    assert.equal(writes.length, writesBefore);
    await page.fill("#cConfirm", "ha-runtime");
    await click("#confirmConsumerBtn");
    await page.waitForSelector("#newKeyPanel:not([hidden])");
    assert.deepEqual(writes.at(-1), {
      path: "/admin/api/consumers/ha-runtime/rotate",
      method: "POST",
      body: { confirm: "ha-runtime" },
    });
    assert.match(await page.locator("#newKeyMeta").innerText(), /Rotated ha-runtime/);
    await click("#dismissNewKeyBtn");
    await click('[data-revoke-consumer="lab-deployer"]');
    await page.fill("#cConfirm", "lab-deployer");
    await click("#confirmConsumerBtn");
    await page.waitForFunction(
      () => document.querySelectorAll("#consumers tbody tr").length === 5,
    );
    assert.equal(writes.at(-1).method, "DELETE");
    assert(await page.locator("#consumerConfirm").isHidden());
    assert(await page.locator("#newKeyPanel").isHidden());
    await nav("settings");
    assert.equal(await page.locator("#backupGenerations tbody tr").count(), 2);
    assert.match(
      await page.locator("#backupDetails").innerText(),
      /\/fixture\/config-backups[\s\S]*20 per file[\s\S]*3 · newest/,
    );
    assert.match(
      await page.locator("#bundleDetails").innerText(),
      /config\.yaml, model-info\.json[\s\S]*providers\.cloud\.api_key/,
    );
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      click("#downloadBundleBtn"),
    ]);
    assert.equal(download.suggestedFilename(), "model-gateway-bundle-fixture.tar.gz");
    state.bundle = {
      ...state.bundle,
      downloadable: false,
      credential_urls: ["providers.cloud.base_url"],
    };
    await refresh();
    assert(await page.locator("#downloadBundleBtn").isDisabled());
    assert.match(
      await page.locator("#bundleMsg").innerText(),
      /providers\.cloud\.base_url/,
    );
    state.bundle = fixture().bundle;
    await nav("catalog");
    await page.waitForFunction(
      () => document.querySelectorAll("#dirModels tbody tr").length === 2,
    );
    assert.match(await page.locator("#catalogSummary").innerText(), /496 models offered[\s\S]*2 routes loaded/);
    assert.match(
      await page.locator("#catalogReview").innerText(),
      /Price moved by more than half[\s\S]*\$2 in \/ \$10 out → \$20 in \/ \$100 out[\s\S]*claude-fable-5.2-or[\s\S]*Test failed/,
    );
    assert.match(await page.locator("#recCurrent").innerText(), /gpt-6.2-sol-chatgpt · automatic/);
    await page.selectOption("#recSlot", "open.text");
    await page.selectOption("#recModel", "glm-5.4-or");
    assert.match(await page.locator("#recFacts").innerText(), /openrouter.*zero retention/);
    page.once("dialog", (d) => d.accept());
    await page.check('#recAlso input[value="cloud.openrouter"]');
    await click("#recApply");
    await page.waitForFunction(() => document.querySelector("#recCurrent").textContent === "glm-5.4-or");
    assert.deepEqual(writes.at(-1), { path: "/admin/api/recommendations", method: "POST",
      body: { "open.text": { model: "glm-5.4-or", expected: "glm-5.3-fw" },
        "cloud.openrouter": { model: "glm-5.4-or", expected: null } } });
    page.once("dialog", (d) => d.accept());
    await click("#recBack");
    await page.waitForFunction(() => document.querySelector("#recCurrent").textContent === "glm-5.3-fw");
    assert.equal(await page.locator("#catalogProviders tbody tr").count(), 3);
    assert.equal(await page.locator("#catalogLines tbody tr").count(), 1);
    await page.selectOption("#lineShow", "");
    assert.equal(await page.locator("#catalogLines tbody tr").count(), 2);
    await click('[data-line-unfollow="anthropic/claude opus"]');
    await page.waitForFunction(() =>
      document.getElementById("catalogMsg").textContent.includes("Stopped following"),
    );
    assert.deepEqual(writes.at(-1), {
      path: "/admin/api/directory/settings",
      method: "PUT",
      body: { lines: { "anthropic/claude opus": false } },
    });
    await click('[data-rank-down="anthropic"]');
    await page.waitForFunction(() =>
      document.getElementById("catalogMsg").textContent.includes("Provider order saved"),
    );
    assert.deepEqual(writes.at(-1).body, { provider_preference: ["openai", "anthropic", "openrouter"] });
    await click('[data-dir-on="gpt-6.2-sol-or"]');
    await page.waitForFunction(() =>
      document.getElementById("catalogMsg").textContent.includes("Turned on gpt-6.2-sol-or"),
    );
    assert.deepEqual(writes.at(-1).body, { models: ["gpt-6.2-sol-or"] });
    await click('[data-hold-reject="openrouter:google/gemini-x"]');
    await page.waitForFunction(() =>
      document.getElementById("catalogMsg").textContent.includes("Kept the previous entry"),
    );
    assert.deepEqual(writes.at(-1), {
      path: "/admin/api/directory/holds/openrouter%3Agoogle/gemini-x",
      method: "POST",
      body: { approve: false },
    });
    state.directory = fixture().directory;
    await refresh();
    await nav("usage");
    assert(
      (await page.locator("#costLimitsTable").textContent()).includes("google-monthly-40"),
    );
    assert(
      (await page.locator("#costLimitsTable").textContent()).includes("Fallback → openrouter"),
    );
    await click('[data-edit-cost-limit="google-monthly-40"]');
    await page.fill("#clLimit", "50");
    await click("#saveCostLimitBtn");
    await page.waitForFunction(() =>
      document.getElementById("costLimitsTable").textContent.includes("$50.00"),
    );
    assert.equal(writes.at(-1).path, "/admin/api/cost-limits/google-monthly-40");
    assert.equal(writes.at(-1).method, "PUT");
    assert.equal(writes.at(-1).body.rules[0].limit_usd, 50);
    await click('[data-ack-alert="test-alert-1"]');
    await page.waitForFunction(() =>
      document.getElementById("alertsTable").textContent.includes("Acknowledged"),
    );
    assert.equal(writes.at(-1).path, "/admin/api/alerts/test-alert-1/ack");
    state.costLimits = fixture().costLimits;
    state.alerts = fixture().alerts;
    await refresh();
    await nav("consumers");
    await click('[data-rotate-consumer="myai-runtime"]');
    await page.fill("#cConfirm", "myai-runtime");
    await click("#confirmConsumerBtn");
    await page.waitForSelector("#newKeyPanel:not([hidden])");
    for (const [hash, tab, detail] of [
      ["#providers/cloud", "connections", true],
      ["#pools", "connections", false],
      ["#presets", "models", false],
      ["#usage/1", "activity", true],
      ["#debug", "settings", false],
    ]) {
      await page.goto(base + "/admin" + hash);
      await page.waitForFunction(
        () =>
          !document.getElementById("refreshBtn").disabled &&
          !document.getElementById("dash").classList.contains("hidden"),
      );
      assert(await page.locator("#panel-" + tab).isVisible());
      if (detail) {
        await page.waitForSelector("#drawer:not([hidden])");
        await click("[data-close-detail]");
      }
    }
    await page.goto(base + "/admin");
    await page.waitForFunction(
      () => !document.getElementById("refreshBtn").disabled,
    );
    await nav("models");
    await nav("connections");
    await page.goBack();
    assert(await page.locator("#panel-models").isVisible());
    await nav("overview");
    fail.add("/admin/api/workspace-pools");
    await refresh();
    assert(await page.locator("#dashErr").isVisible());
    assert.match(await page.locator("#dashErr").innerText(), /stale/);
    assert(await page.locator("#panel-overview").isVisible());
    fail.clear();
    await refresh();
    assert(!(await page.locator("#dashErr").isVisible()));
    await nav("connections");
    delays.set("/admin/api/providers/cloud/stats", 150);
    delays.set("/admin/api/providers/omlx/stats", 400);
    fail.add("/admin/api/providers/cloud/stats");
    await page.locator('#providers [data-open-provider="cloud"]').click();
    await page.evaluate(() =>
      document.querySelector('#providers [data-open-provider="omlx"]').click(),
    );
    await page.waitForTimeout(500);
    assert.match(await page.locator("#drawerBody h2").innerText(), /omlx/);
    assert(
      !(await page.locator("#drawerBody").innerText()).includes(
        "Fixture temporarily unavailable",
      ),
    );
    delays.clear();
    fail.clear();
    await click("[data-close-detail]");
    const labels = await page
      .locator("input,select,textarea")
      .evaluateAll((els) =>
        els
          .filter((el) => !el.labels?.length && !el.getAttribute("aria-label"))
          .map((el) => el.id),
      );
    assert.deepEqual(labels, []);
    await page.focus("#tab-overview");
    await page.keyboard.press("ArrowRight");
    assert.equal(await page.locator(":focus").getAttribute("id"), "tab-models");
    const screenshotDir = process.env.ADMIN_UI_SCREENSHOT_DIR;
    if (screenshotDir) mkdirSync(screenshotDir, { recursive: true });
    for (const viewport of [
      { width: 390, height: 844 },
      { width: 820, height: 1180 },
      { width: 1440, height: 1000 },
    ]) {
      await page.setViewportSize(viewport);
      for (const tab of [
        "overview",
        "models",
        "usage",
        "connections",
        "activity",
        "settings",
      ]) {
        await nav(tab);
        assert(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
          `${tab} overflows at ${viewport.width}`,
        );
        if (screenshotDir)
          await page.screenshot({
            path: path.join(screenshotDir, `${viewport.width}-${tab}.png`),
            fullPage: true,
          });
      }
      await nav("models");
      await click('#models [data-open-model="local-model"]');
      assert(
        await page.evaluate(
          () => document.getElementById("drawer").scrollWidth <= innerWidth,
        ),
        "Detail content overflows",
      );
      await page.focus("#drawer");
      await page.keyboard.press("Tab");
      assert(
        await page.locator(":focus").evaluate((el) => !!el.closest("#drawer")),
        "Focus escaped detail view",
      );
      await page.keyboard.press("Shift+Tab");
      assert(
        await page.locator(":focus").evaluate((el) => !!el.closest("#drawer")),
        "Reverse focus escaped detail view",
      );
      await page.locator("#drawer").evaluate((el) => {
        el.scrollTop = 0;
      });
      if (screenshotDir)
        await page.screenshot({
          path: path.join(screenshotDir, `${viewport.width}-model-detail.png`),
          fullPage: false,
        });
      await click("[data-close-detail]");
    }
    await page.emulateMedia({ colorScheme: "dark" });
    await nav("overview");
    if (screenshotDir)
      await page.screenshot({
        path: path.join(screenshotDir, "1440-overview-dark.png"),
        fullPage: true,
      });
    await page.emulateMedia({ colorScheme: "light" });
    state.status.writes_enabled = false;
    await refresh();
    await nav("connections");
    assert.equal(await page.locator("[data-add-provider]:visible").count(), 0);
    await click('#providers [data-open-provider="cloud"]');
    assert.equal(
      await page.locator("#drawer [data-edit-provider]:visible").count(),
      0,
    );
    await click("[data-close-detail]");
    await nav("consumers");
    assert.equal(await page.locator("[data-add-consumer]:visible").count(), 0);
    assert.equal(await page.locator("[data-rotate-consumer]:visible").count(), 0);
    assert.equal(await page.locator("#consumers th:visible").count(), 3);
    state.models = [];
    state.providers = [];
    state.pools = [];
    state.requests = [];
    await refresh();
    await nav("overview");
    assert(await page.locator("#overviewSetup").isVisible());
    await nav("models");
    assert.match(
      await page.locator("#models tbody").innerText(),
      /No models registered/,
    );
    await nav("connections");
    assert.match(
      await page.locator("#providers tbody").innerText(),
      /No connections configured/,
    );
    invalidAuth = true;
    await refresh();
    assert(await page.locator("#lockedView").isVisible());
    assert.equal(await page.inputValue("#adminKey"), "");
    assert.equal(await page.inputValue("#newKeyValue"), "");
    assert(await page.locator("#newKeyPanel").isHidden());
    assert.equal(
      await page.evaluate(() => sessionStorage.getItem("mg-admin-key")),
      null,
    );
    invalidAuth = false;
    state = fixture();
    await page.goto(base + "/gateway/admin#models/local-model");
    await page.fill("#adminKey", "fixture-admin");
    await click("#unlockBtn");
    await page.waitForSelector("#drawer:not([hidden])");
    await page.waitForFunction(() =>
      document
        .getElementById("drawerBody")
        .textContent.includes("Copy request example"),
    );
    assert.match(
      await page.locator("#drawerBody pre").innerText(),
      /\/gateway\/v1\/chat\/completions/,
    );
    assert.deepEqual(errors, []);
    console.log(
      "PASS: navigation, consumers (add/rotate/revoke, one-time keys), profiles, backups, bundle download, legacy links, back navigation, pools, scoped commands, filters, details, safe editing, discovery, stale/error/auth states, request accounting, keyboard, labels, responsive layouts, read-only, empty state, mounted base path.",
    );
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}
