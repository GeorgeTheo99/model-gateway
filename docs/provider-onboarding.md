# Provider onboarding

OpenAI-compatible and Anthropic-protocol providers and replacement models can be added with a
secret-free YAML profile instead of hand-editing runtime files. Profiles may be
written by hand or generated as reviewable drafts.

## Create-only admin model registration

Importers can discover support through authenticated `GET /admin/api/status`:
`"capabilities": {"create_only_model_registration": true}`. This advertises
support, not permission; admin authentication and the existing admin write gate
still apply.

Send `If-None-Match: *` with the existing JSON body to
`PUT /admin/api/models/{name}` for atomic create-only registration. PUT is a
separate method so older gateways fail with 405 instead of ignoring the header:

- Success returns the existing **200** response, including `name`, `entry`,
  `written_to`, and `reloaded: true` (plus `enabled` when supplied).
- **412 Precondition Failed** means an identifier is already reserved. The
  trimmed URL name and supplied alias/upstream IDs are checked against canonical
  names, aliases, upstream IDs, and alternate IDs in both the catalog and config
  overlay, including disabled entries. No config/catalog/mirror write or
  registry reload occurs on a failed precondition.
- Unsupported `If-None-Match` values (including ETags, lists, empty values, and
  repeated headers) return **400** without mutation. Surrounding HTTP whitespace
  around a single `*` is accepted.
- Omitting the header on PUT returns **428 Precondition Required**. PUT does not
  support `If-Match` updates.
- POST retains legacy **upsert** behavior without a header, and also supports
  the create-only header for compatibility with conditional POST clients.

The check reads current files while holding the same configuration lock as the
write, so concurrent competing creates cannot overwrite each other. Preview is
advisory, not a reservation; importers must send the header on the final PUT.

## Curated profiles (shipped by reference)

A packaged profile with top-level `auto_add: true` is part of the curated model
list (capabilities `onboarding_auto_add.v1`, `layered_catalog.v1`). Its
`provider.display_name` and each model's `display_name` and `zdr` are what
products show. Rollback profiles leave `auto_add` unset.

Curated models are the **shipped layer** of the catalog
([ADR 0002](adr/0002-layered-model-catalog.md)). They are read from the release
on every load, never copied into `model-info.json`. A curated model loads for a
provider that is turned on, has a key, and uses the profile's endpoint and
protocol, so a release's new models, fixes and retirements reach every install
on its next update, with admin writes on or off.

The owner always wins:

- Saving a curated model stores only the fields that differ from the release,
  with the release values they replaced (`shipped_base`); other fields keep
  updating. The effective entry's `origin` lists `overridden` and
  `stale_overrides` (the release changed a field the owner overrides).
- An owner model may take a curated model's alias or alternate id; one using
  its name or upstream id replaces it.
- Deleting a curated model hides it (`catalog.hidden` in `config.yaml`); saving
  it again brings it back.
- `retire.models` hides retired names in every layer, unless the owner lists
  them in `catalog.pinned`; saving a retired name pins it.
  `retire.replaced_by: {old: new}` names a successor.
- `catalog.shipped: none` (or a list of profile ids and model names) loads only
  what is named; new curated models are then not enabled automatically.

At startup the gateway migrates copies older releases made: identical rows are
removed, differing rows keep only their differing fields flagged `review` (the
gateway cannot tell an owner edit from a stale copy), names the owner deleted are
hidden, and the old `auto-added-models.json` ledger is retired. Backups are kept.

To ship a new model, add or extend a curated profile and release the gateway.

## Apply a packaged profile over the admin API

Products that should not carry model specs apply a reviewed profile shipped
with the gateway instead (capability `onboarding_profiles.v1`). Both routes take
a full admin key or a scoped credential holding **both** `providers:manage` and
`models:register` (the `manager` role); anything else is 403. A scoped
credential sees and applies only profiles for its allowlisted providers.

`GET /admin/api/onboarding/profiles` lists the valid top-level
`config/onboarding/*.yaml` files of the running release. Drafts, generated
profiles (with `provenance`), and invalid files are never listed:

```json
{"profiles": [{"id": "fireworks-glm-5.3", "provider": "fireworks",
  "provider_display_name": "Fireworks", "auto_add": true,
  "models": ["glm-5.3-fw", "glm-5.3-flash-fw"],
  "model_details": [{"name": "glm-5.3-fw", "display_name": "GLM 5.3 (Fireworks)",
                     "zero_data_retention": true, "base_model": "glm-5.3"}, ...],
  "provider_defined": true, "has_api_key": false, "applied": false}]}
```

`provider_defined` means the provider's effective endpoint and protocol are the
profile's; `has_api_key` reflects the provider's effective key; `applied` means
every profile model is in the live catalog with the same provider and upstream
id.

`POST /admin/api/onboarding/profiles/{id}` with `{"api_key": "..."}` (or
`null`/no body to keep the provider's key) applies it **additively**, also
subject to the admin write gate:

- A curated profile's models load by reference once its provider has a key; they
  are reported in `added_models`, and other curated models the key unlocks in
  `auto_added_models`. Models already in the catalog (including owner rows under
  a curated name, which win) are reported in `already_present`.
- A non-curated profile's models are copied into the owner's catalog; one
  already registered with the same provider and upstream id is left untouched
  and reported in `already_present`. Its `retire` block is ignored here;
  retirements of non-curated profiles stay with the CLI.
- A missing provider is defined with the profile's `base_url` and `protocol`.
  An existing provider is never moved; only a supplied key replaces its key.
- Before any write, the key must list every profile model (`/models`) and answer a
  short real completion on the first one (Chat Completions, or Messages for
  `protocol: anthropic`), so a key
  without credit never replaces a working one.
- A turned-off provider or profile model is refused, not applied.
- Files, the in-process registry, the alias catalog, and the discovery file are
  updated under the admin write lock; a rejected reload restores every file.

Success returns `{"profile", "provider", "added_models", "auto_added_models",
"already_present", "key_updated", "reloaded": true}`. Errors are `{"detail": message, "code": code}`
with nothing written:

| Status | `code` | Meaning |
|---|---|---|
| 400 | `api_key_required` | No key supplied and the provider has none |
| 400 | `upstream_rejected` | The provider refused the key, does not list a profile model, or did not answer the test completion |
| 400 | `invalid_body` | Body is not an object, or `api_key` is not null or a printable-ASCII string of at most 512 characters without spaces |
| 404 | `profile_not_found` | No packaged profile has that id |
| 409 | `provider_conflict` | The provider has another endpoint or protocol, or is defined outside `providers.<id>` |
| 409 | `model_conflict` | A profile model name or identifier is already used by a different model |
| 409 | `provider_disabled`, `model_disabled` | The owner turned the provider or a profile model off; only a full admin turns it on |
| 400 | `invalid_state`, `write_failed`, `reload_rejected` | The current files are unreadable, a write failed, or the new registry did not load; every file is restored |

Authorization, allowlist, and write-gate refusals are 401/403 with `detail` only.

## Generate a draft

For a simple OpenAI-compatible provider, start with only the provider, HTTPS
base URL, and exact upstream model ID:

```bash
model-gateway onboard generate \
  --provider example \
  --base-url https://api.example.com/v1 \
  --model example-model
```

Generation is non-destructive. By default it attempts read-only `/models`
discovery and saves the draft next to the runtime config, for example:

```text
~/Library/Application Support/model-gateway/onboarding/drafts/example-example-model.yaml
```

The file is never overwritten unless `--force` is explicit. Use `--output
PATH` to select another path, or `--stdout` for inspection. `--stdout` cannot
be combined with `--apply`: every applied generated profile must first exist as
a reviewable file. Output parents are canonicalized through existing symlinks,
and draft output may never collide with the runtime config, live/source model
catalog, the new provider's secret destination, or any existing configured
provider secret file—even with `--force`.

Discovery uses, in order, an explicitly configured environment/Keychain
secret, an existing provider secret whose configured canonical base URL
matches the requested URL, or a hidden interactive prompt after an
unauthenticated endpoint rejects access. A secret is never reused for a changed
endpoint. Generation never stores a newly entered secret. Use `--no-discover`
for an offline minimal draft or
`--require-discovery` when an inconclusive result must fail the command.

### Evidence and unknown fields

Generated profiles remain schema version 1. A top-level `provenance` block
records categorical evidence for generated fields without leaking into model
catalog rows:

```yaml
provenance:
  generator: model-gateway onboard generate
  status: needs_review
  fields:
    /provider/base_url:
      source: operator
      confidence: confirmed
    /models/0/provider_model_id:
      source: provider_models
      confidence: verified
  discovery:
    source: provider_models
    status: verified
    http_status: 200
  unresolved:
    - alias
    - context
    - max_output_tokens
    - thinking
    - vision
    - quirks
    - pricing
```

Sources are `operator`, `provider_models`, `documentation`, `probe`,
`existing_catalog`, or `deterministic_default`. Confidence is categorical
(`verified`, `confirmed`, `observed`, or `default`), never a guessed score.
Provider responses, credentials, authorization headers, prompts, and completion
content are not stored.

Only harmless structure is derived automatically: schema/profile IDs, the
OpenAI protocol, the secret filename, and a gateway model name equal to the
upstream ID. Aliases, limits, thinking behavior, vision, quirks, pricing,
descriptions, and retirement are omitted unless supplied explicitly.

Examples:

```bash
model-gateway onboard generate \
  --provider example \
  --base-url https://api.example.com/v1 \
  --model example-model \
  --alias example \
  --context 128000 \
  --max-output-tokens 16000 \
  --thinking optional \
  --vision \
  --quirk use_max_completion_tokens \
  --pricing-json '{"input": 1.0, "output": 3.0}' \
  --description 'Example model via Example Provider'
```

To attribute an explicit value to documentation, cite the field directly:

```bash
--context 128000 \
--documented context=https://docs.example.com/models/example-model
```

`--docs HTTPS_URL` records a general supporting citation without assigning it
to a field.

### Optional probes

Probes are never automatic because they may consume tokens and can produce
false conclusions. Request only the behavior needed:

```bash
--probe text
--probe tools
--probe vision
--probe reasoning
```

Interactive use asks before sending probes. Non-interactive use requires
`--yes` and a non-prompt credential source. A probe records only its kind,
model ID, timestamp, HTTP status, and outcome. Success demonstrates that exact
request only; it does not automatically add capabilities or request quirks to
the profile.

### Existing models

Applying a model row replaces the prior catalog row. The generator therefore
detects every existing non-structural field—including unknown catalog metadata
—and records any field the draft would remove. Apply is blocked until those
removals are approved. The draft records canonical fingerprints of every
added/replaced and retired catalog row. The transaction engine recomputes the
actual diff and fingerprints while holding the configuration lock; if any
field name or value changed after generation, apply stops and requires a
regenerated draft rather than trusting stale provenance. The same actual-diff
metadata-removal gate also protects hand-written profiles, so deleting the
provenance block cannot bypass it.

Preserve current metadata explicitly with:

```bash
--preserve-existing-metadata
```

Individual preserved fields can still be intentionally dropped:

```bash
--preserve-existing-metadata --drop-existing-metadata vision
```

A provider change may make old capabilities or quirks invalid, so preserved
values remain visibly annotated as `existing_catalog` evidence and must be
reviewed.

## Apply a profile

A reviewed generated draft and a hand-written profile use the same command:

```bash
model-gateway onboard <config-dir>/onboarding/drafts/example-model.yaml --dry-run
model-gateway onboard <config-dir>/onboarding/drafts/example-model.yaml
```

Generation can also apply its saved draft in one invocation:

```bash
model-gateway onboard generate ... --apply
```

`--apply` always saves and reloads the draft first, shows/requests the generated
profile's safety decisions, then passes that same loaded schema-v1 mapping to
the existing transactional `apply_profile()` engine. The engine:

1. writes the key outside the checkout to
   `~/.config/model-gateway/secrets/<provider>.api-key` with mode `0600`, after
   rejecting any canonical target already owned by another configured provider;
2. adds the provider by `api_key_file` reference;
3. atomically replaces added and explicitly retired models in
   `model-info.json`;
4. mirrors the catalog to `MODEL_GATEWAY_MODEL_INFO_SOURCE`;
5. restarts the service, checks configured exports, and verifies health and
   model presence.

Configuration writers share one lock. Every touched file is snapshotted in
memory. If a handled write, service reload, catalog-export, or health
verification error occurs, the command restores those snapshots and reloads
the previous configuration. Abrupt process or machine termination remains
outside this rollback guarantee.

Profiles are idempotent: rerunning one updates the same provider/model without
requiring an already retired model to remain present.

### Kimi K3 Fireworks switchover

The committed `fireworks-kimi-k3.yaml` profile replaces the logical `kimi-k3`
route with Fireworks Standard while preserving its gateway and Pi IDs. Install
the matching `pi-shared` renderer change before changing the live catalog, then
apply and regenerate in this order:

```bash
model-gateway onboard config/onboarding/fireworks-kimi-k3.yaml --dry-run
model-gateway onboard config/onboarding/fireworks-kimi-k3.yaml \
  --non-interactive --yes --confirm-replace kimi-k3
pi-catalog --aliases ~/srv/model-gateway/shared/model-aliases.json \
  --models-out ~/.pi-omlx/agent/models.json \
  --launchers-out ~/.pi/generated/pi-launchers.zsh \
  --pi-agent-dir ~/.pi-omlx/agent --ls99-extras
```

Update any machine-local preset descriptions that name the old provider, then
smoke-test the gateway, Pi, and consuming applications. Keep the Moonshot
provider secret during the initial soak period. To roll back, apply the tracked
profile without the obsolete retirement and regenerate Pi again:

```bash
model-gateway onboard config/onboarding/moonshot-kimi-k3-rollback.yaml \
  --non-interactive --yes --confirm-replace kimi-k3
pi-catalog --aliases ~/srv/model-gateway/shared/model-aliases.json \
  --models-out ~/.pi-omlx/agent/models.json \
  --launchers-out ~/.pi/generated/pi-launchers.zsh \
  --pi-agent-dir ~/.pi-omlx/agent --ls99-extras
```

### Fireworks GLM-5.3 cloud cutover

The committed `fireworks-glm-5.3.yaml` profile installs both exact Fireworks
routes:

- `glm-5.3-fw` → `accounts/fireworks/models/glm-5p3` (text/tools)
- `glm-5.3-flash-fw` → `accounts/fireworks/models/glm-5p3-flash`
  (native multimodal/tools)

Both models are always-thinking with a 1,048,576-token context. The profile
retires the former Fireworks GLM-5.2 route and both Z.ai Coding Plan GLM-5.3
routes. `pi-glm53flash` remains as a provider-neutral compatibility launcher
for the new Fireworks Flash route; provider-specific retired launchers do not.
Local GLM-5.2 and GLM-5.3 Flash entries are intentionally untouched.

```bash
model-gateway onboard config/onboarding/fireworks-glm-5.3.yaml --dry-run
model-gateway onboard config/onboarding/fireworks-glm-5.3.yaml \
  --non-interactive --yes \
  --confirm-retire glm-5.2-fw \
  --confirm-retire glm-5.3-zai \
  --confirm-retire glm-5.3-flash-zai
pi-catalog --aliases ~/srv/model-gateway/shared/model-aliases.json \
  --models-out ~/.pi-omlx/agent/models.json \
  --launchers-out ~/.pi/generated/pi-launchers.zsh \
  --pi-agent-dir ~/.pi-omlx/agent --ls99-extras
```

Before applying on another account, verify both upstream IDs in the
authenticated Fireworks model inventory and run small text/tool probes plus an
image probe against GLM-5.3 Flash.

## Explicit retirement

Retirement accepts exact gateway model names only:

```bash
--retire-model example-model-old
```

The generated profile contains:

```yaml
retire:
  models:
    - example-model-old
```

There is no wildcard, prefix, alias-family, or automatic older-version match.
Interactive apply confirms the exact set separately. Non-interactive apply
requires matching `--confirm-retire MODEL` arguments. These exact confirmations
apply to generated and hand-written profiles; the YAML retirement list remains
the source of intent. If any profile changes an existing model row, apply also
requires an exact `--confirm-replace MODEL` acknowledgement. If replacement
omits current metadata, dry-run lists `metadata_removals` and real apply also
requires `--allow-metadata-removal`. Exact already-applied model rows remain
idempotent and require no replacement acknowledgement.

## Inconclusive discovery

Generation still saves a reviewable draft when `/models` is absent, malformed,
rate-limited, unavailable, or temporarily fails. Model identity remains
unverified and apply retains the normal strict upstream check.

A valid `/models` list that omits the requested model is a conflict, not an
inconclusive result. Authentication failures also remain hard failures for
apply. A successful explicitly requested text probe can provide narrower model
existence evidence when a list endpoint is incomplete. Probe success requires
a valid OpenAI completion shape with non-empty content; the tools probe must
return exactly one `type=function` call to `probe_ok` with arguments exactly
`{}`.

For providers that genuinely lack a usable list endpoint, generated-profile
apply may use:

```bash
--allow-inconclusive-model-check
```

This narrow override is accepted only when the saved provenance shows a real
inconclusive endpoint attempt or successful text probes. `--no-discover` alone
is not overrideable. An authentication failure is always a hard stop, even if
stored probe evidence claims success. A valid model-list conflict requires a
successful targeted text probe. The CLI exposes no broad upstream-skip option.

## Non-interactive and CI use

`--non-interactive` never prompts or falls back to hidden input. Generation may
save a draft with unknown fields, but probes require `--yes`. Apply requires:

- `--yes`;
- an existing configured secret, `--api-key-env NAME`, or Keychain source;
- `--allow-metadata-removal` when the actual catalog diff lists removals;
- one matching `--confirm-replace MODEL` per actual existing-row replacement;
- one matching `--confirm-retire MODEL` per profile retirement;
- the narrow discovery override only when strict `/models` validation is
  intentionally unavailable.

For reproducible CI, generate and review a profile once, commit the secret-free
profile, and apply that fixed file. Avoid regenerating against live provider
metadata on every deployment. If CI intentionally generates, use an explicit
`--output`, `--non-interactive`, `--require-discovery`, and explicit metadata
flags so unresolved or drifting provider data fails visibly.

## Supplying secrets safely

Never put a key directly in a command argument. The default hidden prompt works
without Keychain. For non-interactive automation, refer to an environment
variable:

```bash
model-gateway onboard PROFILE --api-key-env PROVIDER_API_KEY
```

An existing macOS Keychain item may be read with
`--api-key-keychain-service SERVICE`. Keychain creation can fail with `User
interaction is not allowed` in SSH/headless sessions; interactive use falls
back to the hidden prompt.

## Where provider keys are stored

Static provider keys live in mode-0600 files under
`~/.config/model-gateway/secrets/` (override with `MODEL_GATEWAY_SECRET_DIR`),
referenced from `config.yaml` by `api_key_file`. Onboarding and the admin
connection editor both write there; neither writes a key inline. An existing
`api_key_file` reference is updated in place. `MODEL_GATEWAY_PROVIDER_<ID>_API_KEY`
still overrides either source, and OAuth-refreshed tokens (`auth_refresh`) stay
inline because the refresher rewrites them.

Clearing a provider's key or deleting the provider also deletes its own
`<id>.api-key` file (never an owner-supplied or custom-named file, nor one another
config entry still references); older config backups then point at a removed file.
The secret directory belongs to one gateway configuration: do not share it
between installs.

The admin status reports each connection's `api_key_source` (`file`, `inline`,
`env`, `default`, or `missing`) and warns about inline static keys, including
an inline key that silently overrides a key file. Move them without changing
the keys:

```bash
model-gateway secrets migrate --dry-run   # list providers and target files
model-gateway secrets migrate             # write files, rewrite config, restart
```

Config backups taken before migration still contain the inline keys until
backup retention prunes them.

## Hand-written profile format

Complex providers and stable CI workflows may continue using hand-written
profiles in `config/onboarding/*.yaml`:

```yaml
schema_version: 1
id: example-model
provider:
  id: example
  base_url: https://api.example.com/v1
  protocol: openai
  secret_name: example.api-key
models:
  - name: example-model
    provider: example
    provider_model_id: example-model
    alias: example
    context: 128000
    max_output_tokens: 16000
    thinking: optional
    vision: false
    quirks: [no_stream_options]
retire:
  models: [example-model-old]
```

Supported reusable request quirks are:

- `no_stream_options`
- `no_reasoning_params`
- `reasoning_none_with_tools`
- `force_reasoning_effort_max`
- `use_max_completion_tokens`
- `drop_fixed_sampling_fields`
- `reasoning_off_by_default` — an OpenAI reasoning model that doesn't reason
  when no effort is sent (gpt-5.1, 5.2, 5.4), so it keeps `temperature` and
  `top_p` then; see [chatgpt-plan.md](chatgpt-plan.md)
- `named_tool_choice_as_required`
- `inline_image_urls_only`
- `anthropic_tool_result_blocks`
- `zai_glm53_thinking` — normalize Coding Plan effort/toggle aliases to
  GLM-5.3's native `low|high|max`, send the required
  `thinking: {type: enabled}` shape, preserve `clear_thinking`, and default
  unspecified or unknown effort to `max`
- `gemini_tool_schema` — strip JSON Schema keywords Gemini function
  declarations reject (`patternProperties`, `exclusiveMinimum`/`Maximum`,
  `multipleOf`, `$schema`/`$id`/`$comment`) from tool parameters
- `gemini_thought_signatures` — cache per-call `thoughtSignature` values from
  Gemini chat responses and replay them on assistant `tool_calls` that clients
  return without one (falling back to Google's `skip_thought_signature_validator`)
- `openrouter_zdr` — send OpenRouter's `provider: {zdr: true}` routing
  preference so only zero-data-retention endpoints serve the model; requires
  `zdr: true`
- `openrouter_fireworks_only` — send OpenRouter's
  `provider: {only: [fireworks], allow_fallbacks: false}` routing preference
  so only Fireworks serves the model (for example `glm-5.3-flash-or`, which
  then behaves like `glm-5.3-flash-fw`)
- `openrouter_ai_studio_flex` — send OpenRouter's
  `provider: {only: [google-ai-studio/flex], allow_fallbacks: false}` routing
  preference so only Google AI Studio's flex tier (half price, best effort)
  serves a Gemini model. Google keeps those prompts for abuse monitoring, so the
  route takes neither `zdr: true` nor `openrouter_zdr`, and an OpenRouter
  account that enforces zero data retention refuses it

Two optional model fields are for consumers to show:

- `display_name` — a friendly label (1–80 printable characters) naming the
  model and, in parentheses, the route that serves it, e.g.
  `Gemini 4 Argon (OpenRouter)`, `GPT-6.1 Sol (OpenAI)` or
  `GPT-6.1 Sol (ChatGPT plan)`, so the same model on two routes reads apart.
- `zdr` — `true` declares the route keeps zero data retention upstream (for
  example Fireworks serverless open models, or OpenRouter with
  `openrouter_zdr`). Leave it unset when the provider may retain prompts.
- `base_model` and `family` (set together; lowercase letters, digits, dots, or
  hyphens) — `base_model` names the upstream model independently of the route,
  so `claude-opus-5.5` (Anthropic) and `claude-opus-5.5-or` (OpenRouter) both
  carry `base_model: claude-opus-5.5`; `family` (for example `claude`) groups
  the models a client offers one provider choice for. Clients show one row per
  `base_model` and route it through the provider chosen for its family.

One optional field describes a best-effort tier:

- `spot_of` — names the route this one is a cheaper, best-effort (spot) tier
  of, for example `glm-5.3-spot-fw` with `spot_of: glm-5.3-fw` (Fireworks Spot:
  the same model at 30% off, answering 503 when it has no capacity). A spot
  route takes no `base_model`, so a base-model name never binds it. Requested
  by name it runs alone, with no fallback. Its failures never open the
  provider's circuit, which its standard route shares. Only a consumer profile
  that sets `prefer_spot` runs it first and falls back to the standard route
  ([consumer profiles](consumer-profiles.md#spot-tiers)).

Provider-specific request code should only be added when the upstream cannot
be described by these generic compatibility flags.
