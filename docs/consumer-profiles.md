# Consumer Profile Contract

This document defines the version 1 contract for consumer-owned, gateway-enforced routing profiles. See [ADR 0001](adr/0001-consumer-profile-security.md) for the ownership and security decision.

## Identifiers

- Consumer and namespace IDs: lowercase `a-z`, digits, and `-`; 1–32 characters.
- Profile resource ID: `<namespace>/<name>`, for example `ha/automatic-local`.
- Execution selector: `profile:<namespace>/<name>`.
- Profile names use lowercase `a-z`, digits, and `-`; 1–64 characters.
- The `profile:` selector is reserved and never participates in ordinary model or federation resolution.

## Consumer credentials

Identity-aware credentials are configured under `auth.consumer_credentials`. Secret values should be stored in owner-only regular files. `model-gateway consumer add|list|revoke` creates, lists, and removes these entries and their key files; the admin UI Consumers tab can also add, rotate, and revoke them (see [deployment](deployment.md#connecting-consumers)).

```yaml
auth:
  # Existing shared keys remain migration-only and cannot access profiles.
  client_keys: []
  consumer_credentials:
    - id: ha-runtime
      consumer: ha
      key_file: secrets/ha-runtime.key
      namespaces: [ha]
      permissions: [profiles:read, profiles:invoke]
      allow_direct_models: false
    - id: ha-deployer
      consumer: ha
      key_file: secrets/ha-deployer.key
      namespaces: [ha]
      permissions: [profiles:read, profiles:write]
      allow_direct_models: false
```

Rules:

- Credential IDs and consumer IDs are not secrets.
- Prefer `key_file`; inline `key` exists only for tests and portable configuration.
- `key_file` must be a non-symlinked regular file with mode `0600`, bounded to 64 KiB.
- A token may belong to only one credential class/principal.
- Profile APIs require an identity-aware consumer credential. Legacy client keys, unauthenticated loopback access, admin keys, and federation peer keys cannot access consumer profiles.
- A principal may operate only on namespaces listed in its credential record.
- `allow_direct_models` controls ordinary catalog routes separately from profiles.

## Manifest schema

Registration replaces one consumer namespace atomically.

```json
{
  "schema_version": 1,
  "namespace": "ha",
  "source_revision": "home-server@<git-sha>",
  "default_profile": "ha/automatic-local",
  "profiles": [
    {
      "id": "ha/automatic-local",
      "description": "Automatic local Home Automation route",
      "locality": "local_only",
      "credential_policy": "gateway_local",
      "protocols": ["openai_chat", "openai_responses", "anthropic_messages"],
      "routes": {
        "text": "glm-5.2-4.5bit",
        "vision": "gemma4-31b"
      },
      "defaults": {
        "temperature": 0.2,
        "max_output_tokens": 4096,
        "reasoning_effort": "off"
      }
    }
  ]
}
```

### Required fields

- Root: `schema_version`, `namespace`, `source_revision`, `profiles`.
- Profile: `id`, `locality`, `credential_policy`, `protocols`, `routes`.
- Optional profile fields: `description`, `defaults`, `prefer_spot` (see [Spot tiers](#spot-tiers)).
- `routes.text` is required. `routes.vision` is optional and must name a native vision model (`vision: true`). Without it, image requests go to the text route; a text-only text route receives a note in place of each image ([deployment](deployment.md#image-input)). An [audio profile](#audio-profiles) has one `stt` or `tts` route instead.

### Allowed values

- `schema_version`: `1`.
- `locality`: `local_only` (this Mac's loopback oMLX), `trusted_local` (this Mac, or a local model on a federation peer the owner marked `trusted_local`; see [federation.md](federation.md#trusted-local-peers-catalog-schema-2)), `cloud_explicit`.
- `credential_policy`: `gateway_local`, `gateway_managed`, `consumer_byok`.
- `protocols`: one or more of `openai_chat`, `openai_responses`, `anthropic_messages`; or, for an [audio profile](#audio-profiles), exactly one of `openai_audio_transcriptions`, `openai_audio_speech`.

Valid combinations are:

- `local_only` + `gateway_local`
- `trusted_local` + `gateway_local`
- `cloud_explicit` + `gateway_managed`
- `cloud_explicit` + `consumer_byok`

`local_only` + `gateway_local` and `cloud_explicit` + `gateway_managed` are executable. `cloud_explicit` + `consumer_byok` remains a contracted, non-executable capability and returns `403 profile_execution_unavailable` until the gateway provides an explicit BYOK credential-reference contract. Other combinations are rejected with `422`.

### Route validation

- Route targets must be canonical gateway model names, not aliases, provider-native IDs, profile selectors, or federated IDs.
- A `local_only` route must have a complete closure containing only oMLX providers whose effective endpoint is trusted loopback (`localhost` or a loopback IP). Merely naming a remote provider `omlx` is rejected.
- Provider pools must not mix local and cloud candidates.
- Every dependency of a `local_only` route must resolve exclusively through trusted local oMLX providers.
- Every dependency of a `cloud_explicit` route must exclude oMLX and resolve through gateway-configured cloud providers.
- Cross-model fallback is disabled for profile execution, except a `prefer_spot` profile's fallback from a spot tier to its route ([Spot tiers](#spot-tiers)). Same-route transport retry and provider-pool failover are allowed only within the registered route's validated locality closure.
- The gateway records a digest of the validated route closure, including the effective non-secret endpoint identity and protocol. If catalog/config drift changes that closure, invocation fails closed until re-registration. Re-registering the unchanged manifest creates a new bound version when the closure changed.

### Spot tiers

A `cloud_explicit` profile may set `"prefer_spot": true` (capability `profile_prefer_spot.v1`; an older gateway rejects the field with `422`, so consumers send it only when the gateway advertises the capability). Registration then binds, for each route, the catalog route that declares itself a spot tier of it (`spot_of`, [provider onboarding](provider-onboarding.md)) and is available now; a route without one runs as named, so the manifest stays portable. Execution sends the request to the spot tier once, with no retries, and when spot answers `429`, `502`, `503`, `504`, a missing-model `404`, or cannot be connected to, sends the same request to the route itself with its normal retries. A stream that has started is never replayed.

- The spot tier must share the route's single provider endpoint (so its credential and locality) and its request-shaping capabilities (`thinking`, `thinking_format`, `thinking_levels`, `quirks`, `vision`, `api_style`, `system_instruction`, `context`, `max_output_tokens`, `zdr`); otherwise registration fails with `422`.
- The spot binding is part of the route closure digest: removing or changing the spot route fails the profile closed (`409`) until re-registration.
- Spot failures never open the provider's circuit, which the route shares.
- The ledger names and prices the route that served the request; a fallback response carries `X-Model-Gateway-Spot-Fallback: <spot> -> <route>`.
- Snapshots stay unchanged: they show the route, never the spot binding or `prefer_spot`.
- Other profiles, and requests that name a model directly, never use the fallback. A request that names the spot route gets spot alone.

### Audio profiles

With capability `audio.v1`, a profile can route speech instead of chat:

```json
{"id": "ha/listen", "locality": "local_only", "credential_policy": "gateway_local",
 "protocols": ["openai_audio_transcriptions"], "routes": {"stt": "whisper-large-v3-turbo"}}
```

- `openai_audio_transcriptions` takes exactly `routes.stt`, a catalog model with `modality: stt`, and serves `POST /v1/audio/transcriptions`; `openai_audio_speech` takes exactly `routes.tts`, a model with `modality: tts`, and serves `POST /v1/audio/speech`.
- An audio profile has no other protocols or routes, no `defaults` and no `prefer_spot`; a chat profile has no audio routes. A route whose model has another modality is rejected with `422`.
- Locality, credential policy, route binding, namespace and `profiles:invoke` checks are those of chat profiles. A `trusted_local` audio route must be on this Mac: peers export chat models only.
- Invoking a profile through the other audio endpoint or a chat endpoint, or a chat profile through an audio endpoint, returns `403 profile_protocol_denied`.

### Defaults

Defaults apply only when the request omitted an equivalent explicit control. The gateway never overwrites an explicit caller value. Supported defaults are:

- `temperature` (dropped for an OpenAI reasoning model unless its reasoning effort is `none`; see [chatgpt-plan.md](chatgpt-plan.md))
- `max_output_tokens`
- `reasoning_effort`

Protocol translation maps `max_output_tokens` to the native request field without changing the semantic limit.

## Registry storage

Configure the machine-local durable registry under `profiles.registry_path` (a
relative path resolves beside `config.yaml`) or with
`MODEL_GATEWAY_PROFILE_REGISTRY`. The gateway writes immutable versions using
an owner-only lock and atomic replace/fsync. Both the registry and its `.lock`
file are operational state: back them up and never commit them.

```yaml
profiles:
  registry_path: consumer-profiles-registry.json
```

## Snapshot APIs

All endpoints require an identity-aware consumer credential and namespace authorization.

### Register latest namespace snapshot

`PUT /v1/profiles/{namespace}/snapshot`

- First registration requires `If-None-Match: *`.
- Updates require `If-Match: "<current-etag>"`.
- Request bodies are strict JSON (duplicate keys and non-finite values are rejected) and limited to 1 MiB.
- Missing precondition: `428 Precondition Required`.
- ETag mismatch: `412 Precondition Failed`.
- Identical canonical content is idempotent and returns the current snapshot/version.
- Successful mutation returns `200` and `Cache-Control: no-store`.
- Namespace history and the shared registry have bounded storage quotas; an over-quota update is rejected without replacing the last-known-good registry.

### Read latest snapshot

`GET /v1/profiles/{namespace}/snapshot`

- Honors `If-None-Match` with `304`.
- Returns `ETag`, `Vary` for every accepted credential header, and:
  `Cache-Control: private, max-age=60, stale-if-error=86400`.

### Read immutable version

`GET /v1/profiles/{namespace}/snapshot/{gateway_version}`

- Honors `If-None-Match` with `304`.
- Returns `Cache-Control: private, max-age=31536000, immutable`.

### Response shape

```json
{
  "schema_version": 1,
  "namespace": "ha",
  "source_revision": "home-server@<git-sha>",
  "gateway_version": 3,
  "registered_at": "2026-08-27T00:00:00Z",
  "default_profile": "ha/automatic-local",
  "profiles": [
    {
      "id": "ha/automatic-local",
      "locality": "local_only",
      "credential_policy": "gateway_local",
      "executable": true,
      "protocols": ["openai_chat", "openai_responses", "anthropic_messages"],
      "routes": {"text": "glm-5.2-4.5bit", "vision": "gemma4-31b"},
      "defaults": {}
    }
  ]
}
```

Snapshots never expose tokens, provider credentials, provider URLs, filesystem paths, provider-native IDs, or internal route-binding material.

## Execution

Clients invoke a profile by placing its execution selector in the normal `model` field:

```json
{"model": "profile:ha/automatic-local", "messages": [{"role": "user", "content": "..."}]}
```

Request flow:

1. Authenticate the consumer principal.
2. Parse the reserved profile selector.
3. Authorize `profiles:invoke` and the selector namespace.
4. Load the latest registered snapshot.
5. Verify protocol permission and executable credential/locality policy.
6. Select the vision route for a request with images when the profile has one, otherwise the text route.
7. Revalidate the route binding and defaults against the live catalog/config.
8. Resolve the route with gateway-local or gateway-managed provider credentials.
9. Apply missing defaults and execute the concrete model without forwarding the consumer credential upstream.
10. Keep the original profile identity in gateway audit metadata.

Headers such as locality or namespace hints cannot relax profile policy. A profile selector received from a federation peer is rejected and is never forwarded.

## Error contract

- `401`: no valid consumer credential.
- `403`: missing permission, cross-namespace attempt, direct-model denial, or contracted-but-disabled profile execution.
- `404`: authorized namespace/profile/version does not exist.
- `409`: registered route binding no longer matches live gateway configuration.
- `412`: mutation ETag mismatch.
- `422`: invalid manifest or unsupported profile policy combination.
- `428`: mutation precondition missing.
- `503`: profile registry unavailable or an otherwise valid local route is unavailable.

Errors use the existing OpenAI or Anthropic envelope for inference endpoints and `Cache-Control: no-store` for profile API errors.

## Consumer stale-cache behavior

Consumers cache only authenticated snapshot responses, keyed by namespace and ETag. On discovery failure they may use a validated last-known-good snapshot for at most the advertised `stale-if-error` window. A stale snapshot may populate selectors/default labels, but it cannot authorize or execute a route without model-gateway. Consumers must never fall back to reading `model-info.json` or inventing concrete model policy.

## Catalog packs

A product can also register the models it needs that no release ships, such as
a package-owned local model (capability `catalog_packs.v1`;
[ADR 0002](adr/0002-layered-model-catalog.md)):

```http
PUT /v1/catalog/packs/ha
Authorization: Bearer <ha-deployer key>

{"schema_version": 1, "namespace": "ha", "source_revision": "home-server@<sha>",
 "models": [{"name": "qwen3.8-27b", "provider": "omlx", "omlx_id": "qwen3.8-27b-8bit-30gb",
             "pricing_status": "unmetered"}],
 "requires": ["glm-5.3-flash"]}
```

- The credential needs `profiles:write` on the namespace; `GET` needs `profiles:read`.
- Each `PUT` replaces the namespace's pack; `DELETE` removes it.
- Pack models load between the shipped catalog and the owner's catalog: they
  cannot reuse a shipped or another pack's identifier (`409 pack_conflict`), and
  the owner can override or hide them.
- `requires` names shipped models or base models the product's profiles need;
  the response's `unmet_requires` lists those this gateway cannot serve now.
- Profile routes may name a base model; registration binds the route available then.

