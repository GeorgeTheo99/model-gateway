# Model Gateway Deployment and Auth Rollout

## Current deployed state

The production launchd service is `com.local.model-gateway`.

- Working directory: `~/srv/model-gateway/current`
- Source repo: `~/local_code/model-gateway`
- Deployed via push to local bare repo: `~/repos/model-gateway.git`
- Runtime port: `9111`
- Health check: `GET http://127.0.0.1:9111/health`
- Admin UI: `GET http://127.0.0.1:9111/admin`

As of commit `e5ba25a`, the live service has:

- `/admin` available.
- `/admin/api/*` fail-closed with `401` until an admin key is configured.
- `/v1/*` protected with `401` unless a valid client (or admin) key is sent.

Both admin and client auth are **currently enabled** on the deployed service.
Keys live in the gitignored runtime config `~/srv/model-gateway/shared/config/config.yaml`
(symlinked into the deploy tree as `config/config.yaml`) under the `auth:` section.
The launchd plist does **not** carry auth env vars, keeping secrets out of the
repo and the plist.

## Where keys are configured

Admin/client keys are read from two sources, merged at runtime (env takes
precedence over config):

1. `auth:` section in `config/config.yaml` (canonical; gitignored, holds provider keys too):

   ```yaml
   auth:
     admin_keys:
       - "<admin-key>"
     client_keys: []  # migration-only shared keys; prefer consumer_credentials
   ```

   Each field accepts a list or a single comma-separated string. Reloaded on
   `POST /admin/api/reload` (and on service restart).

2. Env vars `MODEL_GATEWAY_ADMIN_KEY` / `MODEL_GATEWAY_CLIENT_KEYS`
   (comma-separated), which override/extend config. Useful for ad-hoc overrides
   without editing the file.

The launchd plist (`com.local.model-gateway`) only sets `MODEL_GATEWAY_*` path env vars,
including `MODEL_GATEWAY_CLIENT_KEYS_FILE` (a private file of newline-separated
legacy client keys that must stay readable and non-empty while configured); key
values are intentionally not wired into the plist template in `server-ci`
`install-launchagents` to avoid committing secrets. `model-gateway onboard`
passes the same key source to its post-reload `/v1` verification.

## Consumer profile credentials

Identity-aware credentials are configured only under
`auth.consumer_credentials`. Each credential maps one token to a consumer,
namespace ACLs, profile permissions, and the separate `allow_direct_models`
grant. Prefer a non-symlinked mode-`0600` `key_file`; inline `key` is retained
for tests and portable configurations. Consumer, legacy, admin, and federation
tokens must not overlap.

`models` limits `allow_direct_models` to a list of names
(`model-gateway consumer add NAME --role runtime --allow-direct-models --model M`,
repeatable, or `models` in `POST /admin/api/consumers`). A listed name, alias or
upstream id permits its catalog entry under any of its identifiers; a listed
base model permits requests by that base-model name (ADR 0002 R1), not its
individual routes; a federated `<peer>/<id>` must be listed itself. Every other
model is `403 direct_model_access_denied`, whether or not it exists. A retired
name is served only when its successor is permitted too, and configured
`model_fallbacks` are off for the credential. `/v1/models`, `/v1/models/canonical` and `/v1/debug/thinking` list
only what it may call. `models` cannot be combined with `profiles:write`,
`providers:manage` or `models:register`, which could route around it. Admin
status reports names that match nothing (`auth.unmatched_model_allowlists`) and
the legacy client keys still configured (`auth.deprecated_legacy_client_keys`).
See [ADR 0003](adr/0003-scoped-access-and-lightweight-local-models.md).

Profile snapshot APIs and `profile:<namespace>/<name>` inference selectors never
accept legacy, admin, anonymous, or federation identity. Adding at least one
consumer credential also counts as configured `/v1` authentication for bind
safety. See [consumer-profiles.md](consumer-profiles.md) for the manifest,
registry, ETag, and execution contract.

## Local AI credentials

`local_ai:manage` (`model-gateway consumer add ... --local-ai`) allows
`GET /admin/api/status` (reduced body) and `GET`/`POST /admin/api/local-ai`
(status, add, cancel; writes need `MODEL_GATEWAY_ADMIN_WRITES`). It needs no
`providers` allowlist and grants nothing else; removing local AI needs the CLI.

## Catalog settings credentials

`catalog:manage` (`model-gateway consumer add ... --catalog`) lets an application
show and change the models.dev catalog settings
([ADR 0005](adr/0005-models-dev-directory.md)): `GET /admin/api/directory`,
`GET /admin/api/directory/models`, `PUT /admin/api/directory/settings` (provider
order and policy, followed lines, turned-on models), `POST
/admin/api/directory/sync`, `POST /admin/api/directory/holds/{id}`, and the Databricks
workspace coverage `GET /admin/api/databricks` and `POST /admin/api/databricks/discover`
([ADR 0006](adr/0006-databricks-directory.md)). It needs no
`providers` allowlist and grants nothing else; writes need
`MODEL_GATEWAY_ADMIN_WRITES`.

## Owner-added provider credentials

`providers:custom` (`model-gateway consumer add ... --custom-providers`) lets an
application add OpenAI-compatible providers at any address its owner enters.
It needs no `providers` allowlist: such providers get reserved
`custom-<slug>` ids, and the credential can see and change only the ones it
created (a full admin sees and changes all of them).

| Endpoint | Does |
|---|---|
| `GET /admin/api/custom-providers` | Lists this credential's providers and their models |
| `POST /admin/api/custom-providers/discover` | `{base_url, api_key?, allow_lan?}`: checks the address and returns `{base_url, network, models}`, writing nothing |
| `POST /admin/api/custom-providers` | `{name, base_url, api_key?, allow_lan?, models}`: adds the provider and models once it lists them all and answers a test completion on the first |
| `GET /admin/api/custom-providers/{id}/available` | Lists the models it offers now, with its saved key |
| `POST /admin/api/custom-providers/{id}/models` | `{models}`: adds more of its models, after the same checks |
| `POST /admin/api/custom-providers/{id}/key` | `{api_key}`: replaces (`""` removes) the key once the provider answers with it |
| `DELETE /admin/api/custom-providers/{id}` | Removes the provider, its models, and its key file |

Writes need `MODEL_GATEWAY_ADMIN_WRITES`; refusals are `{"detail", "code"}` with
nothing written. Destinations:

- A host name must use https; plain http is allowed only to an IP address or
  `localhost`. TLS, not a DNS answer that could change after the check, then
  decides what the gateway talks to.
- Loopback is always allowed. An address on the owner's network (private
  ranges, unique-local IPv6, `100.64.0.0/10` tailnets) needs `allow_lan: true`.
- Link-local, multicast, unspecified and other non-routable addresses, and
  cloud metadata services (including `fd00:ec2::254` and `100.100.100.200`),
  are never allowed; a host name with any such address is refused.
- The address is checked with DNS when saved, and again, without DNS, before
  each request. Redirects are not followed, and a model list over 2 MB is
  refused.

`allow_lan` records the owner's consent in the client; the credential holding
`providers:custom` is the security boundary, since whoever holds it can also
set the flag. Providers speak the OpenAI protocol with a bearer key (none for a
server added without one), without custom headers, and declare no zero data
retention, so clients show retention as unknown. Their models route only by
their gateway names (`custom-<slug>-<upstream id>`), never by upstream id, so
they cannot take over another route's identifier. `custom-` provider ids are
reserved for this: a hand-configured `custom-` provider's upstream ids do not
route either. A gateway holds at most 20 such providers of up to 50 models
each. For OpenAI itself, use the curated `openai-gpt` profile: only the
`openai` provider gets OpenAI's `max_completion_tokens` handling.

## Scoped management credentials

A consumer credential with the `manager` role lets an application manage its
own providers through the admin API without a full admin key. Its
`providers` allowlist is required and bounds every grant:

| Permission | Allows, for allowlisted providers only |
|---|---|
| `providers:manage` | `GET /admin/api/status` (reduced body), `GET /admin/api/providers` (filtered), `POST /admin/api/providers/{id}/validate`, and `POST /admin/api/providers/{id}` to set or clear the key of a provider the owner has already defined |
| `models:register` | Create-only `PUT`/`POST /admin/api/models/{name}` with `If-None-Match: *` |
| Both | `GET /admin/api/onboarding/profiles` (filtered) and `POST /admin/api/onboarding/profiles/{id}` to apply a reviewed profile packaged with the gateway, additively |

```yaml
auth:
  consumer_credentials:
    - id: ha-manager
      consumer: ha
      key_file: secrets/consumers/ha-manager.key
      namespaces: [ha]
      permissions: [providers:manage, models:register]
      providers: [fireworks]
```

A provider already defined anywhere (config, a synonym or `workspaces` key,
environment overrides, or built-in defaults) counts as existing: a manager must
use its canonical id, may omit `base_url`/`protocol` (the effective values are
kept), and may only change its key. Create-only registration also refuses
identifiers in a federation peer's namespace (409).

Applying a packaged onboarding profile is the one reviewed path that may define
a missing allowlisted provider, and only with the profile's own `base_url` and
`protocol`. It adds only models that are not yet registered, never retires or
replaces one, and refuses (409, nothing written) when the provider already has
a different endpoint or a model name or identifier belongs to another model.
See [provider-onboarding.md](provider-onboarding.md#apply-a-packaged-profile-over-the-admin-api).

Otherwise, adding a provider, changing
an existing provider's `base_url`, `protocol`, or `default_headers`,
updating or deleting models, deleting providers, reload, and consumer
credential management still require a full admin key. The admin write gate
(`MODEL_GATEWAY_ADMIN_WRITES`) applies to scoped writes too. Granting a provider
lets the credential replace that provider's key for every client that routes to
it, so allowlist only providers the application owns.

## Auth environment variables

These are optional overrides for the config-file keys above.

### `MODEL_GATEWAY_ADMIN_KEY`

Protects the admin API only.

- Affects: `/admin/api/*`
- Does not affect: `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/health`
- Safe first rollout step.

Programmatic admin calls must include one of:

```bash
Authorization: Bearer $MODEL_GATEWAY_ADMIN_KEY
x-api-key: $MODEL_GATEWAY_ADMIN_KEY
```

The browser UI at `/admin` still loads without a key, but its API calls return `401` until the key is entered in the UI.

For temporary local development only, admin auth can be bypassed with:

```bash
MODEL_GATEWAY_ALLOW_UNAUTHENTICATED_ADMIN=true
```

Do not use that when the gateway is reachable beyond trusted local development.

### `MODEL_GATEWAY_CLIENT_KEYS`

Protects client/model APIs.

- Affects: `/v1/models`, `/v1/models/canonical`, `/v1/debug/thinking`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`
- Does not affect: `/health`
- Format: comma-separated accepted tokens, or a private key file selected by `MODEL_GATEWAY_CLIENT_KEYS_FILE`.

Recommended portable value when enabling client auth:

```bash
MODEL_GATEWAY_CLIENT_KEYS=cloud
```

Full server deployments instead generate a mode-`0600` per-host key under the
model-gateway shared runtime tree and set `MODEL_GATEWAY_CLIENT_KEYS_FILE` in
the LaunchAgent. This keeps the generated credential itself out of readable
plist files. The file may contain multiple newline-separated keys; the current
server profile temporarily retains the historical `cloud` token for existing
Pi/my-ai clients while Home Automation uses the generated first-line key. An
explicitly configured but unreadable, symlinked, permissive, empty, or oversized
key file fails closed with HTTP `503`.

Clients must then send one of:

```bash
Authorization: Bearer cloud
x-api-key: cloud
```

Admin keys are also accepted on `/v1/*`, so an admin token can be used for debugging.

### Non-loopback bind safety

Startup fails closed when `MODEL_GATEWAY_HOST` is not loopback
(`127.x.x.x`, `localhost`, `::1`) and no `/v1` client keys are configured
(via `MODEL_GATEWAY_CLIENT_KEYS`, `MODEL_GATEWAY_CLIENT_KEYS_FILE`,
`auth.client_keys`, or `auth.consumer_credentials` in config.yaml). An
unauthenticated gateway on `0.0.0.0`
would expose provider credentials as free model access to the whole network.

For a trusted private network the check can be explicitly bypassed:

```bash
MODEL_GATEWAY_ALLOW_UNAUTHENTICATED_NONLOCAL=true
```

`GET /v1/models/canonical` is the client-safe logical inventory for selectors and
catalog consumers. Unlike alias-expanded `/v1/models`, it returns one row per
logical model, includes unavailable models with sanitized availability reasons,
and exposes only canonical IDs, safe capabilities, and cloud preset metadata.
It never returns provider-native IDs, filesystem paths, pricing, credentials, or
federated imports.

Rows have a fixed set of keys. A client that wants more asks for them with
`?include=display_name,zero_data_retention` (unknown names are ignored, so
older gateways simply omit them): `display_name` is the catalog's friendly
label or `""`, and `zero_data_retention` is `true` for local models and for
cloud models whose catalog entry declares `zdr: true`. `family` and
`base_model` (both `""` when unset) group the routes to one upstream model;
with `owned_by` (the route's provider) a client can show one row per model
and let the user pick the provider.

### Native video input

Request `?include=video_input` to learn the serving route's transport. Missing or
empty means do not send a video. Neither `vision` (images) nor `modality: video`
(generation) implies video understanding.

- `video_url`: in a Chat Completions user message, send a part
  `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,…"}}`.
  The gateway adapts this for Google's OpenAI endpoint. The complete JSON body
  must fit the gateway's 64,000,000-byte limit and any lower provider limit.
- `video_read`: use Responses with a client-executed `video_read` tool and
  `input_video_reference`. Keep the video locally and answer metadata/read
  requests with only the requested frames and audio. This is not a Files upload.

These use a profile's vision route if present. Set
`model_gateway.video_provider` to the discovered `owned_by` to refuse a provider
change between discovery and submission (409), including on a frame-only Chat
Completions review. Unsupported transports return
400. A video request never retries on a different model or provider. The
gateway does not fetch, transcode or store a copy of the clip.

## Federation peer auth

Federation authentication is separate from ordinary client/admin auth and is
configured only under `federation.peers`. It always fails closed—even when
`MODEL_GATEWAY_CLIENT_KEYS` is unset and ordinary `/v1` client access is open.

- `GET /v1/federation/catalog` requires `X-Model-Gateway-Source` plus the
  configured source peer credential as a Bearer token.
- Peer-forwarded model requests additionally require the configured owner and a
  single direct `Via` hop.
- The importer never forwards a client's authorization header; it constructs a
  new request with the peer credential.
- Peer credentials are not admin keys and grant no `/admin/api/*` access.
- Use a unique secret for each node pair. Possession authorizes catalog reads and
  direct model invocation as that pair's configured peer; it does not authorize
  admin APIs, ordinary client identity, or another peer relationship. Never
  reuse client/admin/provider keys or one pair's secret for another pair.

Prefer reciprocal mode-`0600` `api_key_file` entries and HTTPS peer URLs. See
[federation.md](federation.md) for setup and loop-protection details.

## Known consumer compatibility

Known clients that already send the default `cloud` token and should continue working if `MODEL_GATEWAY_CLIENT_KEYS=cloud` is enabled:

- Pi artifacts generated by `pi-shared/bin/pi-catalog`
  - Generated `models.json` uses `apiKey: cloud` for the model-gateway provider.
- `server/voice-gateway/nlu/chat_client.py`
  - Defaults `MODEL_GATEWAY_API_KEY` to `cloud`.
- `server/scripts/probe-thinking-shapes.py`
  - Cloud endpoint default token is `cloud`.

Known no-header probes/checks (updated to use `/health`, which stays unauthenticated):

- `server/scripts/install-home-server.sh`
  - Now probes `http://127.0.0.1:9111/health` (liveness) instead of `/v1/models`.
- `server/docs/operations/HOME_SERVER_BACKEND_DISTRIBUTION.md`
  - Documents `curl -fsS http://127.0.0.1:9111/health` for unauthenticated liveness,
    plus an authenticated `/v1/models` example.
- Any ad-hoc `curl http://127.0.0.1:9111/v1/*` without `Authorization` or `x-api-key`
  will now return `401`; use `/health` for liveness or send `Authorization: Bearer cloud`.

## Recommended rollout order

This rollout is now complete. The steps are retained as a reference for
re-running on a fresh install or another machine.

1. Deploy the code first while leaving `/v1/*` open (no `auth:` section in config).
2. Configure `auth.admin_keys` in `config/config.yaml` and restart the service.
3. Verify:

   ```bash
   curl -fsS http://127.0.0.1:9111/health
   curl -fsS http://127.0.0.1:9111/admin
   curl -i http://127.0.0.1:9111/admin/api/status   # 401
   curl -fsS -H "Authorization: Bearer $ADMIN_KEY" \
     http://127.0.0.1:9111/admin/api/status
   ```

4. Update no-header probes to use `/health` (unauthenticated liveness).
5. Add `auth.client_keys: ["cloud"]` to config and restart.
6. Verify:

   ```bash
   curl -i http://127.0.0.1:9111/v1/models                       # 401
   curl -fsS -H "Authorization: Bearer cloud" http://127.0.0.1:9111/v1/models
   ```

## Service commands

Restart/status are managed by `server-ci`:

```bash
server-ci restart --model-gw
server-ci restart --status
```

Launchd inspection:

```bash
launchctl print gui/$(id -u)/com.local.model-gateway
```

Live service smoke check:

```bash
curl -fsS http://127.0.0.1:9111/health
curl -i http://127.0.0.1:9111/admin/api/status                       # 401 without key
curl -fsS -H "Authorization: Bearer cloud" http://127.0.0.1:9111/v1/models | jq '.data | length'
curl -fsS -H "Authorization: Bearer cloud" http://127.0.0.1:9111/v1/models/canonical | jq '.data | length'
```
