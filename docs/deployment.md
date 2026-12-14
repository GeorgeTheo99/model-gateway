# Deployment

`model-gateway` is the canonical gateway service. `cloud-gateway` is retired; do not recreate legacy checkouts, bare repos, LaunchAgents, or environment variables.

## Portable macOS install (consumer machines)

Install with Homebrew, or run directly from a clone; neither needs `server-ci`, a bare repo, or a CI hook:

```bash
brew install georgetheo99/tap/model-gateway
model-gateway install     # config + empty catalog + launchd plist + start + /health verify

# or from a clone:
git clone https://github.com/GeorgeTheo99/model-gateway.git ~/local_code/model-gateway
cd ~/local_code/model-gateway
./install.sh              # uv sync + the same steps; or: ./install.sh --no-start
```

The installer creates `config.yaml` (with a generated admin key) and an empty `model-info.json` catalog (marked `"allow_empty": true`, so the gateway starts before the first model is registered) in `~/Library/Application Support/model-gateway/` when absent, installs the `com.local.model-gateway` LaunchAgent and verifies `/health`. The repository does not ship model routes, local model paths, or per-machine pricing; to reuse a reviewed catalog, copy it there before installing. A clone install also symlinks `model-gateway` into `~/.local/bin` and runs `uv run python -m src.main`; a Homebrew install runs from the version-independent `opt` path with the locked virtualenv it builds in `$(brew --prefix)/var/model-gateway/venv`, so `brew upgrade model-gateway && model-gateway restart` keeps the same LaunchAgent. Re-running `install` replaces a catalog that still holds only the placeholder seeded by older installers. Installs that predate 0.2 keep using an existing checkout-local `config/config.yaml`, `model-info.json` and `~/srv/model-gateway/shared/ledger.db`.

Operator commands:

```bash
model-gateway status
model-gateway logs -f
model-gateway restart
model-gateway update      # clone installs: git pull --ff-only + uv sync + restart + verify
model-gateway admin       # copy the admin key and open the admin UI
model-gateway env
model-gateway consumer add|list|revoke   # see "Connecting consumers"
model-gateway bundle export|import       # see "Moving to another machine"
```

Portable defaults are env-overridable. During `install`, the resolved bind host, port, and admin write mode are persisted in the owner-only `~/Library/Application Support/model-gateway/install.env`; later `update`, `restart`, `status`, and fresh shell sessions recover that assignment before falling back to the legacy defaults. Updates re-exec the newly pulled operator script before rewriting the LaunchAgent, so future installer changes use the current resolution logic. An explicit environment value still takes precedence when intentionally re-running `install`.

When upgrading from a version that predates persisted bind configuration, first pull the checkout directly with `git -C <model-gateway-checkout> pull --ff-only`, then run `MODEL_GATEWAY_PORT=<currently-installed-port> model-gateway install --no-start` (and include `MODEL_GATEWAY_HOST` if customized). Normal `model-gateway update` commands are safe afterward. This one-time step is necessary because an already-running older Bash script cannot adopt update logic that has not yet been pulled.

- `MODEL_GATEWAY_CONFIG=~/Library/Application Support/model-gateway/config.yaml`
- `MODEL_GATEWAY_MODEL_INFO=~/Library/Application Support/model-gateway/model-info.json`
- `MODEL_GATEWAY_MODEL_INFO_SOURCE=` the `MODEL_GATEWAY_MODEL_INFO` path
- `MODEL_GATEWAY_HOST=127.0.0.1`, `MODEL_GATEWAY_PORT=9111`
- `MODEL_GATEWAY_ADMIN_WRITES=true` on a fresh install: the admin UI can manage
  connections, models, and consumer credentials with the admin key generated
  into a fresh config (the admin API stays locked while no key is configured). Install with
  `MODEL_GATEWAY_ADMIN_WRITES=false` for a read-only dashboard. An install that
  predates this setting stays read-only on `update`; opt in with
  `MODEL_GATEWAY_ADMIN_WRITES=true model-gateway install`. A gateway started
  without this variable, for example `uv run python -m src.main`, is read-only.
- `MODEL_GATEWAY_LEDGER_PATH=~/Library/Application Support/model-gateway/ledger.db`
- `MODEL_GATEWAY_LOG_DIR=~/Library/Logs/model-gateway`
- `MODEL_GATEWAY_BACKUP_DIR=~/Library/Application Support/model-gateway/backups/config`
  (always keep this private state outside diagnostic log trees)

The ledger database and any SQLite WAL/SHM sidecars are restricted to mode
`0600`. Configuration/catalog backups are stored in a mode-`0700` directory as
mode-`0600` files and retain 20 generations per managed file by default
(`MODEL_GATEWAY_BACKUP_RETENTION`, bounded to 1–1000). On startup, legacy
`<log-dir>/config-backups` and the former Home Server package path
`~/Library/Application Support/HomeServer/ci/logs/config-backups` are validated,
retention-pruned, clamped private, and atomically moved
to the configured backup directory before serving requests. Log and backup
roots may not overlap. Uvicorn request access logging is disabled because request
URLs can contain temporary capabilities; structured usage remains available in
the ledger.

After install, run `model-gateway admin` to add provider connections in the admin UI, or edit `config.yaml`; provider keys go in mode-0600 `api_key_file`s (see [provider onboarding](provider-onboarding.md#where-provider-keys-are-stored)). A fresh generated config intentionally has `providers: {}`, so catalog entries remain unavailable until providers are configured. If you deliberately expose the gateway beyond loopback (`MODEL_GATEWAY_HOST=0.0.0.0`), configure `auth.client_keys` and firewall rules first.

## Component package

`packaging/component/` builds `com.local.model-gateway.component`, an unsigned
Installer component package that products (Home Server) embed and that also
installs on its own:

```bash
packaging/component/scripts/build-component-pkg.sh --version 0.25.0 --out-dir dist/component [--ref REF] [--product]
packaging/component/scripts/build-component-pkg.sh --version 0.25.0 --out-dir dist/component --dry-run
packaging/component/scripts/verify-component-pkg.sh dist/component/ModelGateway-component-0.25.0.pkg
```

- The build needs a clean tree; `--version` must equal `src/version.py` at
  `REF`. It exports only runtime files (`bin/model-gateway`, `src`, `scripts`,
  `config`, `local-models`, `local-runtime`, `media-runtime`, `pyproject.toml`, `uv.lock`,
  `LICENSE`, `README.md`; regular Git blobs only) to
  `/Library/Application Support/ModelGateway/package/gateway/`, with the helper
  in `ModelGateway/bin/`, a sorted `manifest.sha256` of both, and
  `package/release.plist` (format 1: version, `release_name`
  `<version>-<commit12>`, source commit, capabilities, and the manifest,
  helper, and postinstall hashes). `--dry-run` stages and verifies the payload
  in `DIR/ModelGateway-X.dry-run` without `pkgbuild`. The built package is
  checked with `REF`'s own `verify-component-pkg.sh` and `postinstall`; to
  verify a package later, use the verifier from the revision it was built from
  (it requires a byte-identical `postinstall`, root authorization, no
  relocation, and the `release.plist` postinstall timeout). Signing and
  notarization are separate release steps.
- The root `postinstall` runs only system tools (`PATH=/usr/bin:/bin:/usr/sbin:/sbin`;
  nothing from Homebrew or the user's home). Installer never removes files an
  older package version installed, so it first deletes files under
  `ModelGateway/bin` and `package/gateway` that this package's manifest (bound
  by `release.plist`) does not list, refusing anything that is not a root-owned,
  single-link regular file. It then verifies every staged file against the
  manifest and the bindings in `release.plist` (the read-only check is also
  available as `postinstall --verify-payload DIR`, which the build and verifier
  use), records the target user in `ModelGateway/target-user.plist` (the console user
  on first install, or `MODEL_GATEWAY_TARGET_USER`), and runs
  `model-gateway-install-from-pkg` as that user with a clean environment under a
  timeout. Its log is `/var/log/model-gateway-pkg-install.log`.
- The per-user helper acts on the existing `com.local.model-gateway`:

| Existing LaunchAgent | Action |
|---|---|
| None | Install a release, start, verify (refused if an orphaned `current` points at a newer release) |
| Component-owned, older | Upgrade: new release, swap `current`, restart, verify; roll back to the previous release on failure |
| Component-owned, same version | Verify the running gateway; if it does not verify, reinstall the active release's LaunchAgent and verify again, else fail. A different build of the same version is reported and kept |
| Component-owned, newer | Nothing (a downgrade is refused) |
| Legacy Home Server bundle (`HomeServerCIPath`, `WorkingDirectory` under `HomeServer/runtime/current/model-gateway`) | Nothing; the Home Server package imports it (see [Migrating a Home Server bundled gateway](#migrating-a-home-server-bundled-gateway)) |
| Any other owner (git checkout, Homebrew, server-ci) | Nothing (attach-only); prints what it found |

- A component-owned plist carries `ModelGatewayComponentRoot` (the state root,
  `~/Library/Application Support/model-gateway`) and runs from the
  version-independent `current` symlink. Releases live in
  `releases/<version>-<commit12>/`, each with its own venv built by uv from the
  bundled `uv.lock` (uv from `PATH` or Homebrew; the helper fails clearly
  without it, and building uses only a uv-managed Python, so it may download
  wheels and a Python). `current/.package`
  names `MANAGER=model-gateway-pkg`. The helper keeps the active and previous
  releases and links `~/.local/bin/model-gateway` when that path is free.
- Installing runs `model-gateway install` from the new release: the seeded
  `config.yaml` has **no admin key** (products use scoped consumer
  credentials; add `auth.admin_keys` yourself to use the admin UI), and the
  port is 9111 or the first free port in 9112–9159, persisted in `install.env`.
  Verification requires the exact `/health` body, an owner-only
  `endpoint.json` for this version and port, and the ownership marker.
- An upgrade writes `.pending-rollback` (the previous release) before it swaps
  `current` and removes it once the new release verifies or the rollback does.
  If an upgrade is interrupted, the next run rolls back to that release before
  anything else. Local AI setup jobs run through `current`, so an upgrade
  mid-download re-runs the job on the new release.
- Re-running the same package changes nothing once the gateway verifies. Removing the component is
  `model-gateway uninstall` (state is kept) plus deleting
  `/Library/Application Support/ModelGateway` and
  `pkgutil --forget com.local.model-gateway.component`.

### Migrating a Home Server bundled gateway

Home Server 0.4.x ran its own gateway (`com.local.model-gateway` with
`HomeServerCIPath`) and local AI (`com.local.home-server-inference`). After
this package is staged, the Home Server package helper runs, as the user:

```bash
"/Library/Application Support/ModelGateway/bin/model-gateway-install-from-pkg" \
  --import-legacy-home-server "$HOME/Library/Application Support/HomeServer"
```

It runs `src/legacy_import.py` in phases around a normal install of this
release:

1. **Preflight** (changes nothing). Both legacy plists must carry
   `HomeServerCIPath=<root>/ci/bin/server-ci`; the gateway must be healthy on
   the port in `<root>/ci/config/install.env`
   (`INSTALLED_SERVER_MODEL_GATEWAY_PORT`, `INSTALLED_SERVER_OMLX_PORT`, which
   must match the plists); the local AI setup job must not be running; the
   installed model must be the one this package's `local-models/` manifest
   names; no component state (`config.yaml`, `ledger.db` or its SQLite
   sidecars, `secrets/`, `local-ai/`, …) or `com.local.omlx` may exist; the
   Home Server root, the model, `models/cache`, and `inference` must be on the
   state root's volume, with room for the oMLX environment and the copies.
2. **Prepare**, recorded step by step in
   `~/Library/Application Support/model-gateway/state/migration-journal.json`
   (every created or moved path is written there first):
   - with local AI, rebuild oMLX from the bundled locked `local-runtime/` into
     `local-ai/omlx-<version>` with uv (`UV_PYTHON_PREFERENCE=only-managed`) and
     check Metal, before anything stops;
   - stop the setup job, gateway, and inference jobs (each only when
     `launchctl print` shows it loaded from the legacy plist); a setup job
     that started since preflight is not stopped: the import fails and rolls
     back;
   - snapshot, without models, into
     `<root>/backups/w3-migration-<timestamp>-<pid>-<random>/`:
     `runtime/shared/model-gateway`, `runtime/shared/inference`, `install.env`,
     both plists, and the ledger through the SQLite backup API;
   - remove the two legacy plists (the snapshot holds them), so a restart
     mid-import cannot load the legacy gateway or inference again;
   - copy (never move) the gateway state: `config.yaml` with consumer
     `key_file`s rewritten to `secrets/consumers/<id>.key` (0600),
     provider `api_key_file`s to `secrets/providers/<provider id>.api-key`
     (two different keys that would share a file stop the import; key paths
     are written resolved and absolute), `profiles.registry_path`
     to `state/consumer-profiles.json`, and a legacy `exports.model_aliases`
     to the state root; `ha-manager` also gains `local_ai:manage` and `ha-runtime`
     becomes profile-only (`allow_direct_models: false`). Providers,
     models, and the catalog are kept; any other value that still names the
     Home Server root stops the import. Also `model-info.json`, the ledger,
     the profile registry, `secrets/client.keys` (the new LaunchAgent keeps it
     as `MODEL_GATEWAY_CLIENT_KEYS_FILE`), and an `install.env` that keeps the
     legacy gateway port;
   - with local AI, rename `models/mlx/<model>` and `models/cache` into
     `local-ai/models/`, move `inference/{api.key,settings.json,model_settings.json}`
     into `local-ai/inference/` with their paths rewritten, copy
     `local-ai-setup.json` to `local-ai/status.json`, write `com.local.omlx`
     (`ModelGatewayRoot=<state root>#<label>`, the legacy oMLX port), and make
     the `omlx` provider the `managed_by: local_ai` block (`api.key` is 0600).
3. **Install** this release exactly like a fresh install, on the imported
   config and port, and verify `/health` and `endpoint.json`.
4. **Finish**: start `com.local.omlx`, check its health, require every imported
   consumer credential (`ha-runtime`, `ha-deployer`, `ha-manager`) to be listed
   with a usable key and local AI to report installed and managed, then mark the
   journal `completed`.

| Exit | Stdout marker | Meaning |
|---|---|---|
| 0 | `MODEL_GATEWAY_IMPORT=imported` | Imported and verified |
| 0 | `MODEL_GATEWAY_IMPORT=already-imported` | The journal records a completed import and the component owns the label |
| 1 | `MODEL_GATEWAY_IMPORT=rolled-back` | Failed; rolled back and the legacy jobs restarted (without this line: failed before anything changed) |
| 2 | `MODEL_GATEWAY_IMPORT=refused` | Preflight refused; nothing changed |
| 3 | `MODEL_GATEWAY_IMPORT=rollback-failed` | Rollback incomplete (errors are in the journal); a re-run retries it |
| other nonzero | none | An unexpected error or a kill: the journal's `state` is the outcome (no journal: nothing changed) |

- An interrupted run (journal `in-progress`) resumes on the next run, for the
  same Home Server root and label only; a failure rolls back from the
  journal, which first records `rolling-back` (an interrupted rollback is
  retried by the next run, never resumed as an import): stop and remove the
  component's gateway (and `current`) and its oMLX, each separately; rename
  the models and inference files back (restoring rewritten settings from the
  snapshot); move the component state the import created (`config.yaml`,
  `ledger.db*`, `secrets/`, and `state/` except the journal) into
  `<backup>/component-at-rollback/`; remove the other paths the journal
  created; restore the legacy plists from the snapshot; and bootstrap the
  jobs it stopped. If the component's gateway cannot be stopped, nothing
  else is undone and the rollback is `rollback-failed`. If its oMLX cannot be
  stopped, local AI and the inference plist stay in place, no legacy job is
  started (the legacy gateway plist is restored, so it loads at the next
  login), and the rollback is `rollback-failed`. The snapshot is kept either
  way.
- After success the legacy `runtime/shared/model-gateway` and inference
  directories stay in place; the Home Server package switches to attached mode
  and then moves them into its backup. Until a run finishes or rolls back, the
  plain package helper leaves the import alone.
- Journal fields for the Home Server helper: `state` (`in-progress`,
  `completed`, `rolling-back`, `rolled-back`, `rollback-failed`),
  `home_server_root`, `label`, `backup_dir`, `gateway_port`, `omlx_port`,
  `local_ai`, `model_id`, `consumers`, `steps`, `created`, `moved`.
- Tests inject faults with `MODEL_GATEWAY_MIGRATION_FAIL_AT=<step>[,<step>]` or
  `MODEL_GATEWAY_MIGRATION_INTERRUPT_AT=<step>`, honored only with
  `MODEL_GATEWAY_MIGRATION_TEST=1` (the root postinstall passes neither).

## Connecting consumers

Each project connects with its own consumer credential and finds the gateway
through a discovery file, so nothing hardcodes a port or home directory.

```bash
model-gateway consumer add myai --role runtime --allow-direct-models
model-gateway consumer add myai --role deployer   # registers profile snapshots
model-gateway consumer add ha --role manager --provider fireworks   # keys/new models for fireworks only
model-gateway consumer add ha --role manager --provider fireworks --local-ai   # also add local AI
model-gateway consumer list                       # ids, permissions, key status; never values
model-gateway consumer revoke myai-deployer       # removes the entry and deletes its key file
```

- `add` creates credential `<consumer>-<role>` with a generated mode-`0600`
  key file at `<config dir>/secrets/consumers/<id>.key` (directory `0700`).
  `runtime` grants `profiles:read` + `profiles:invoke`; `deployer` grants
  `profiles:read` + `profiles:write`; `manager` grants `providers:manage` +
  `models:register`, limited to its `--provider` allowlist (see
  [scoped management](deployment-auth.md#scoped-management-credentials)).
  `--local-ai` adds `local_ai:manage` to any role (see [Local AI](#local-ai)),
  `--custom-providers` adds `providers:custom` (see
  [owner-added providers](deployment-auth.md#owner-added-provider-credentials)),
  and `--catalog` adds `catalog:manage` (see
  [catalog settings](deployment-auth.md#catalog-settings-credentials)).
  The namespace defaults to the consumer
  id (`--namespace` is repeatable). Re-running an identical `add` is a no-op;
  an existing valid key file at the default path is adopted, not replaced, and
  a missing one is regenerated.
- The first credential on a gateway with no `client_keys` switches `/v1` from
  open to key-protected; `add` prints a warning when that happens.
- `revoke` deletes only the managed `secrets/consumers/<id>.key` file (a key
  file elsewhere is kept), and refuses to remove the last `/v1` credential,
  because that would reopen `/v1` without authentication.
- `add`/`revoke` back up and validate `config.yaml` (rolling back on any
  credential overlap), then restart the gateway. They require the installed
  LaunchAgent to be loaded and to target the same config.

The admin UI **Consumers** tab lists the same credentials and, with
`MODEL_GATEWAY_ADMIN_WRITES=true`, can add, rotate, and revoke them in the
running gateway (no restart). A key generated by add or rotate is returned once,
with `Cache-Control: no-store`, and shown once in the browser; it is never listed
again. Rotate replaces only the managed `secrets/consumers/<id>.key` file, so the
old key stops working immediately: every consumer holding a copy (for example an
`env.local` or another machine) must be updated. Rotate and revoke require typing
the credential id to confirm. The same tab shows registered profile namespaces,
their latest snapshot, and version history (read-only).

On every start and `/admin/api/reload` the gateway writes the owner-only
discovery file `~/Library/Application Support/model-gateway/endpoint.json`
(`MODEL_GATEWAY_ENDPOINT_FILE` overrides the path; an empty value disables it):

```json
{
  "version": 1,
  "service": "model-gateway",
  "base_url": "http://127.0.0.1:9111/v1",
  "health_url": "http://127.0.0.1:9111/health",
  "port": 9111,
  "model_aliases": "/Users/me/Library/Application Support/model-gateway/model-aliases.json",
  "client_key_file": null,
  "consumers": {
    "myai-runtime": {
      "consumer": "myai", "namespaces": ["myai"],
      "permissions": ["profiles:read", "profiles:invoke"],
      "allow_direct_models": true,
      "key_file": "/Users/me/.../secrets/consumers/myai-runtime.key"
    }
  },
  "local_runtime": {"managed": true, "base_url": null, "health_url": null}
}
```

It contains paths only, never key values. `local_runtime.managed` is false when
another `com.local.omlx` owns this Mac's local AI; `base_url`/`health_url` name
the gateway-owned oMLX once it is installed.

## Local AI

One gateway per Mac owns local AI for every product attached to it. The release
curates the models it can install, each with the memory it needs on Apple
silicon, and serves any that fit side by side
([ADR 0003](adr/0003-scoped-access-and-lightweight-local-models.md) section 3):

| Model | Payload | Macs with |
|---|---|---|
| `qwen3.8-27b` (8-bit) | 30 GB | 48 GiB and up |
| `qwen3.8-27b-4bit` | 16 GB | 32 GiB and up |
| `inkling-2-mini` (3-bit oQ3e) | 13.7 GB | 24 GiB and up |

Both Qwen builds serve base model `qwen3.8-27b`, so a request or profile naming
it is served by whichever is installed (ADR 0002 R1); `add` with no model gives
a 24 to 31 GiB Mac Inkling 2 Mini, base model `inkling-2-mini`. Inkling always
thinks: its levels are minimal to max (its chat template's `reasoning_effort`,
`thinking_format: inkling-chat-template`). With oMLX's memory guard at a 24 GB
Mac's GPU limit (17.7 GiB on macOS 26) a 28,769-token prompt fits its 32,768
token window; nothing smaller than 24 GiB is offered.

```bash
model-gateway local-ai status [MODEL] [--json]  # eligible, managed, installed, state, progress; every model
model-gateway local-ai add [MODEL]              # default: the first model above this Mac can run
model-gateway local-ai cancel                   # stop a download; a later add resumes it
model-gateway local-ai remove [MODEL]           # one model, or (none, or the last) the runtime and all its state
```

`add` launches a one-shot setup job (one at a time) from
`~/Library/Application Support/model-gateway/local-ai/launchd/` (never
`~/Library/LaunchAgents`, so it does not rerun at login). The job downloads the
pinned payload in `local-models/` over HTTPS only (resumable, capped at
150 Mbit/s, SHA-256 verified per file) into `local-ai/models/staging/`, outside
oMLX's model directory, then, for the first model, builds oMLX 0.8.5 (with its `audio` extra) from the locked
`local-runtime/` project with uv, installs the `com.local.omlx` LaunchAgent
(loopback, port `MODEL_GATEWAY_LOCAL_AI_PORT`, default 9110), adds the `omlx`
provider (key file `local-ai/inference/api.key`, mode 0600, marked
`managed_by: local_ai` so admin provider key edits and deletes refuse it) to
this gateway, restarts the gateway, and requires a real completion through
`/v1`. A later model joins the running runtime: the job writes oMLX's
`model_settings.json`, asks oMLX to rescan (`/admin/api/reload`, which unloads
its loaded models; the next request loads its model again), and bumps
`local-ai/catalog-generation`, which the gateway checks every 5 seconds to
reload its catalog. Nothing restarts, unless the running oMLX is an earlier
release's build (`local-ai/omlx-<version>`): it keeps serving its models until
the next `add` (never a request's on-demand install), which builds this
release's oMLX and restarts it on that build with every model (a newer model
may need it). If that fails, the earlier LaunchAgent and its models are put
back; once the new build passes its check, earlier builds are deleted. Models that a registered `local_only`
profile routes to are pinned (kept loaded); registering a profile that would
pin more than 75% of the Mac's memory in payloads fails with
`409 local_memory_exceeded`. oMLX keeps one request at a time
(`--max-concurrent-requests 1`): on the memory-bound Macs local AI targets, a
second concurrent request would grow the KV cache instead. The model itself is never copied into `model-info.json`: while the
gateway manages `omlx` and the payload is installed, it loads from the release
in the shipped catalog layer (ADR 0002, profile `local-ai`), whatever
`catalog.shipped` selects, so a release's fixes to it reach every install and
the owner can still override or hide it. Adding local AI again unhides it.
The startup migration turns copies earlier releases wrote (or a Home Server
import) into sparse overrides, dropping identical ones, and once hides an
installed model the owner had deleted. A custom `MODEL_GATEWAY_STATE_DIR` is
recorded in the gateway's LaunchAgent (and read back by later commands) so the
gateway finds the payload; setup refuses a LaunchAgent with another one.
Without an admin key the job cannot authenticate to a `/v1` that requires keys
(a package install with product consumers); then it
completes against oMLX with oMLX's own key and requires the gateway's config
and catalog to route the model there, rather than adding a standing
credential that would also close `/v1` to anonymous local clients. If Model Gateway is upgraded while the job downloads, the job
restarts itself on the new release before installing. `add` returns the
current status without doing anything once local AI is installed.
Progress is in `local-ai/status.json` (`queued`, `downloading`, `installing`,
`done`, `failed`, `cancelled`; status reports `interrupted` when an active job
stopped heartbeating). Products drive the same flow with
`GET /admin/api/local-ai[?model=]` and `POST /admin/api/local-ai`
(`{"action": "add"|"cancel", "model"?}`) using a
`local_ai:manage` credential or a full admin key.

Once the runtime exists, the owner can let requests install more models:

```yaml
local_ai:
  auto_install: [qwen3.8-27b-4bit]
```

A request for a listed model (by its name or base model) that has no route
here, on this Mac or a trusted federation peer, starts its setup job and is
answered at once with `503 model_installing` and `Retry-After` (seconds,
estimated from the bytes left to download); it is never held open. Later
requests follow the same job. `503 model_install_busy` means another model is
installing; `503 model_not_installable` (no `Retry-After`) means the Mac lacks
the memory or disk, or the last attempt failed or was cancelled, which only the
owner retries (`local-ai add`). An interrupted download resumes on the next
request. Nothing installs on demand before the first `add`, and a model whose
base model another installed model serves is served by that model instead.
`GET /v1/models/canonical?include=local_install` lists the models a request
would install, with `"local_install": "on_demand"` and `available: false`.

With `local_ai.open_models: true`, the owner can also pin any Hugging Face MLX
repository at a commit, then install it like a curated model:

```bash
model-gateway local-ai pin NAME OWNER/REPO REVISION [--context N] [--max-output-tokens N] [--vision]
model-gateway local-ai add NAME
model-gateway local-ai unpin NAME     # once it is removed
```

Pinning builds the model's manifest from Hugging Face's listing at that
revision: LFS files carry its SHA-256, and every other file is downloaded and
checked against its Git blob id before it is hashed. Only weights,
configuration, tokenizer, template and documentation files are accepted; a
repository with Python files, `auto_map` or `trust_remote_code`, a gated
repository, or one without a license is refused. A sharded model needs its
`model.safetensors.index.json`; a single `model.safetensors` is accepted too.
The memory floor is 1.6 times the payload (at least 16 GiB). A pin's name may
not reuse any model, alias, or base-model name, and a pin has no base model.
The pin lives in `local-ai-pins/NAME.json` in the state directory, outside the
payload and runtime directories, so removing local AI keeps it; every install
verifies against it, and only its context, output limit, vision and description
are read from it. A pin whose file is invalid is ignored, and a later
release's local AI model with the same name takes precedence; either way
`unpin NAME` takes its payload out of oMLX and deletes it. A pin does take
precedence over a later release's catalog row (a cloud route, say) that uses
one of its identifiers. Only
the CLI or a full admin key (`POST /admin/api/local-ai/pins`,
`DELETE /admin/api/local-ai/pins/NAME`) can pin; turning `open_models` off later
stops new pins, not existing ones. A pin must be a chat model: installing it
requires it to answer a short completion check.

`remove MODEL` deletes one of several installed models the same way, without a
restart. `remove` (or removing the last model) unwires the provider and models,
stops and deletes the runtime and its models, then restarts the gateway once so
`endpoint.json` no longer advertises it. It also works after `model-gateway uninstall` (which warns when this
gateway's local AI is still installed); then only local AI's own files change.

The oMLX LaunchAgent and setup job record `ModelGatewayRoot` as
`<state directory>#<gateway launchd label>` (the gateway's LaunchAgent sets
`MODEL_GATEWAY_LAUNCHD_LABEL` and `MODEL_GATEWAY_PLIST_DIR`; a gateway with a
non-default label installed before 0.4.0 needs `model-gateway install` once
before `add`). A
`com.local.omlx` without this gateway's value, such as a developer's own oMLX or
another gateway's, is never modified: status reports `managed: false` and
`add`/`remove` refuse. Jobs are stopped only when launchd loaded them from this
gateway's plist. `add` also refuses when the gateway already has a different
`omlx` provider or a different model with the same name. Consumers should resolve their
settings in this order: explicit environment variable, then `endpoint.json`,
then their built-in default.

## Media generation

Image and video generation is optional and runs in **media-gen**, its own
loopback service ([ADR 0004](adr/0004-local-image-and-video-generation.md)).
The release curates the models it can install:

| Model | Kind | Download | Memory to run | M3 Ultra time | License |
|---|---|---|---|---|---|
| `flux3-image-klein` | image | 20 GB | 28 GiB (Macs with 44 GiB and up) | ~31 s at 1024² | FLUX Kommunity (gated) |
| `qwen-image-2.1` | image, strong text rendering | 33 GB | 74 GiB (90 GiB and up) | ~3.5 min at 1328² | Qwen Research (non-commercial) |
| `ideogram-4.6-dev` | image generation and editing | 35 GB | 96 GiB admission floor (112 GiB and up) | ~101 s cold at 1024², ~84 s warm edit | Ideogram 4.6 Non-Commercial (gated) |
| `ltx-2.5` | video with audio | 45 GB | 40 GiB (56 GiB and up) | ~3 min for 5 s at 1280×704 | LTX-2 Community (gated) |
| `wan2.2-i2v-a14b` | silent image-to-video | 43 GB | 128 GiB admission floor (144 GiB and up) | ~5 min 16 s for 1 s at 512×288; larger clips not benchmarked | Apache-2.0 |

Each owner downloads the weights and is bound by the model's license, so `add`
shows it and asks to accept it (`--accept-license` accepts it without asking).
Gated models also need their terms accepted on Hugging Face while signed in,
then `hf auth login` (or `HF_TOKEN`) on this Mac. A release that retires models
deletes their files the next time `add` builds it (`media-gen prune`).

```bash
model-gateway media status [--json]   # managed, running, every model and whether it is installed
model-gateway media add MODEL [--accept-license]   # build media-gen (first time), download, start, wire the gateway
model-gateway media remove [MODEL]    # one model, or (none, or the last) the service and all its state
```

Wan requires a multipart `input_reference` image. It produces silent 16-fps video,
accepts 1–5 seconds, and defaults to 832×480. It requires both `ffmpeg` and `ffprobe`.
The pinned MLX-Video engine comes from Git, **not** the unrelated PyPI package of that name.

`add` runs in the foreground. It builds media-gen and its engines (mflux,
Ideogram 4.6 Dev on PyTorch MPS, ltx-2-mlx, MLX-Video) from the locked `media-runtime/` project with uv into
`~/Library/Application Support/model-gateway/media/venv`, downloads the
model's pinned files through `media-gen pull` (HTTPS only, resumable, capped at
`MODEL_GATEWAY_MEDIA_DOWNLOAD_MBPS`, default 150, each file's SHA-256 or Git
blob hash verified), installs the `com.local.media-gen` LaunchAgent (loopback,
port `MODEL_GATEWAY_MEDIA_PORT`, default 9112, key file `media/api.key`, mode
0600), checks that media-gen serves the model (an image model generates one
512×512 image), then adds the `media` provider (`managed_by: media`, so admin
provider edits refuse it) and bumps `local-ai/catalog-generation`, which the
gateway checks every 5 seconds to reload its catalog. The models load from the
shipped catalog layer (profile `media`), like local AI's. Adding a later model
restarts media-gen on the current build, which fails any video still
generating. With this gateway's own oMLX, media-gen unloads oMLX's least
recently used idle models when it needs the memory; for an oMLX run outside
Model Gateway, set `MODEL_GATEWAY_MEDIA_OMLX_URL` (and
`MODEL_GATEWAY_MEDIA_OMLX_API_KEY_FILE`) when running `media add`. Videos with audio need
`ffmpeg` on the service's `PATH` (Homebrew's is included); without it, videos
are silent.

Clients call the OpenAI-shaped endpoints on the gateway:

- `POST /v1/images/generations` (`b64_json` only; extensions `seed`, `steps`, `guidance`).
- `POST /v1/images/edits` (multipart: the same fields plus one to three `image`
  or `image[]` files, each up to 20 MiB): an image edited from, or composed of,
  reference images. FLUX 3 Image Klein and Ideogram 4.6 Dev only. Ideogram uses
  12 steps by default, does not support `guidance`, and limits aspect ratios to 6:1.
- `POST /v1/videos` (JSON, or multipart with an `input_reference` image;
  `seconds` 1-15; `size` snapped to multiples of 64, so `1280x720` becomes
  `1280x704`), then
  poll `GET /v1/videos/{id}` until `completed` and fetch
  `GET /v1/videos/{id}/content`. `GET /v1/videos` lists the caller's videos,
  `DELETE /v1/videos/{id}` cancels or deletes one. A video belongs to the
  credential that created it; videos expire after 24 hours.

Media models are left out of `/v1/models`, `/v1/models/canonical`, profiles,
federation and the Pi alias export. `?include=modality` lists them, each row
with `modality` (`chat`, `image` or `video`). Chat endpoints refuse them with
400, model allowlists apply, and requests are never retried. A media row can
also be added to an owner catalog by hand (`"modality": "image"`,
`"provider": "media"`, `"pricing_status": "unmetered"`) for a media-gen the
gateway does not manage.

### Speech to text and text to speech

Catalog rows with `"modality": "stt"` or `"modality": "tts"` (on oMLX, whose
runtime this gateway builds with oMLX's `audio` extra, or on a cloud provider)
answer OpenAI's audio endpoints (capability `audio.v1`):

- `POST /v1/audio/transcriptions`: a multipart upload with one `file` (at most
  25 MiB for the whole body, whether or not it declares a `Content-Length`) and
  the usual text fields, which are forwarded as sent.
- `POST /v1/audio/speech`: a JSON body of at most 1 MB. The audio bytes come
  back with the provider's `Content-Type`; with `"stream": true` they are
  relayed as the provider produces them. A provider error is relayed whole,
  never as a started stream.

`model` names an audio model directly (model allowlists and
`allow_direct_models` apply) or an `stt`/`tts` profile
([consumer profiles](consumer-profiles.md#audio-profiles)), so a profile-only
credential can use audio. Like media models, audio models are left out of
`/v1/models`, `/v1/models/canonical`, federation and the Pi alias export unless
`?include=modality` asks for them; chat endpoints refuse them with 400 and name
the audio endpoint. A provider's `consumers` grant applies as it does to chat
(an excluded credential gets 404, directly or through a profile). Each request
goes to the provider once, is refused through federation, and is recorded in the
ledger without its body.

With `"stream": true` (`true`, `1` or `yes`) in the multipart fields, a
transcription is relayed as the provider produces it, like streamed speech.

Blocking cost-limit policies are enforced on both audio endpoints: a request is
refused with 429 `cost_limit_exceeded` when a policy matching its provider and
caller is exceeded. Audio rows themselves are recorded with `cost_usd = NULL`
(unmetered) until per-minute and per-character pricing exists, so only the
spending the ledger meters elsewhere can exceed a policy.

A local AI runtime installed before this release (oMLX 0.8.4, without the
`audio` extra) gains the extra, and the audio models' dependencies, on the next
`model-gateway local-ai add` or reinstall, which rebuilds it from the locked
`local-runtime/` project.

### Custom LoRA profiles

An owner can add their own LoRA adapter on top of a curated model, on this Mac
only. Releases never ship or install one, and the curated model stays the
default. LTX-2.5 and Qwen-Image 2.1 accept adapters: a single `.safetensors`
file of `lora_A`/`lora_B` pairs. For LTX-2.5 that is ComfyUI `diffusion_model.*`
naming, or bare `transformer_blocks.*` keys, as ltx-2-mlx reads them; for
Qwen-Image 2.1, `diffusion_model.*` or `transformer.*` naming on the layers mflux
maps (ai-toolkit's fused `img_mlp.gate_up` included). A profile on an image model
is an image model, on a video model a video model.

```bash
model-gateway media custom import PATH --base ltx-2.5 --name NAME \
  --license "LICENSE" --source "URL or your own training" [--strength 1.0] [--display-name TEXT]
model-gateway media custom enable custom-NAME    # route it; disable stops routing it
model-gateway media custom describe custom-NAME "TEXT"   # what it is for, trigger words; "" clears
model-gateway media custom list [--json]
model-gateway media custom remove custom-NAME    # forget it and delete its copy
```

A description (also `import --description`, up to 500 characters) says what the
profile is for and how to prompt it. `/v1/models?include=modality` returns it as
`custom_description` on that profile's row, so a client that picks models for the
owner, such as Myai Studio, can choose it when a request matches; without one, a
client should use the profile only when asked for it by name.

`import` checks the whole file before keeping it: safetensors only (no pickle),
F16, BF16 or F32 tensors that tile the file exactly, and every tensor half of a
LoRA pair whose shapes match a layer of the base model. The engines skip keys
they do not recognise, so an adapter for another model or format is refused
instead of quietly changing nothing. A file that passes is copied, read-only, to
`media/home/custom/adapters/<sha256>.safetensors`, and the profile is recorded
with its base model, license, source and strength, **disabled**. `enable`
checks the base is installed and media-gen serves the profile (otherwise it is
left disabled), then adds a `custom-NAME` row to the catalog (its `custom_base`
names the curated model; `/v1/models?include=modality` shows it too). The worker checks the adapter's
SHA-256 before every generation and fuses it into a separate load of the model,
so the curated model is never changed. Its memory floor is the base model's plus
4 GiB and the adapter's size.

Shape checks prove the engine will apply an adapter, not that it was trained for
this base model: import only adapters made for it. The adapter's license and the
base model's license both bind its use; keeping the file on this Mac does not
lift either. Removing the base model stops routing its profiles (removing the
last installed model is refused while profiles exist); `media remove` without a
model deletes them with everything else. A video already queued keeps the
adapter it was queued with. The custom commands need the media-gen this release
pins: after updating Model Gateway, run `media add` for an installed model first.

## Moving to another machine

A bundle carries providers, the catalog, and registered profiles without any
secrets:

```bash
model-gateway bundle export --out ~/gateway-bundle.tar.gz   # on the source machine
./install.sh                                                # on the new machine
model-gateway bundle import ~/gateway-bundle.tar.gz --dry-run
model-gateway bundle import ~/gateway-bundle.tar.gz          # add --force to replace existing content
```

- Export keeps only the content sections (`providers`, `workspaces`, `pools`,
  `models`, `model_overrides`, `model_fallbacks`), strips every inline
  `api_key` and auth-like `default_headers`, and rewrites home-directory paths
  as `~/...`. Provider `api_key_file`
  references are kept, so import lists the key files the new machine still
  needs (add them with `model-gateway onboard` or the admin UI).
- Machine-layout sections (`auth`, `federation`, `exports`, `profiles`) always
  stay with the target machine. Recreate consumer credentials there with
  `model-gateway consumer add`.
- The admin UI (**Settings & diagnostics → Backups & export**) can download the
  same bundle and shows the backup directory, retention, and backup counts. The
  download is refused when a URL embeds userinfo, a query string, or a fragment;
  export those on the gateway host instead.
- Import refuses to replace existing providers, models, or profiles without
  `--force`, backs up every file it writes, and validates like an admin
  reload (catalog, credentials) before restarting. If the
  restarted gateway fails its health check, the previous files are restored
  and the gateway is restarted on them.
- Bundles are trusted input: an imported provider's `base_url` receives the
  key in its `api_key_file` on this machine. `--dry-run` lists every
  `provider_endpoints` URL and key-file pair for review.
- Imported profile snapshots bind to the source machine's routes. If the new
  machine's providers differ, invocation fails closed (`409`) until the
  consumer re-registers its manifest.

The installer refuses to overwrite/stop/remove an existing `com.local.model-gateway` plist whose `WorkingDirectory` points somewhere else (for example a CI-managed runtime checkout). Use `model-gateway install --force` or `MODEL_GATEWAY_FORCE=1` only when you intentionally want this clone to adopt that LaunchAgent label.

## Dev-server deploy flow (maintainer)

The maintainer's own CI-driven dev-server deployment is documented separately
in [deployment-dev-server.md](deployment-dev-server.md). Consumer machines do
not need it — use the portable install above.

## Provider config

`model-info.json` is a machine-local, Git-ignored catalog. `MODEL_GATEWAY_MODEL_INFO` selects the live copy. `MODEL_GATEWAY_MODEL_INFO_SOURCE` may select a second machine-local mirror used by admin/onboarding writes; it is not a Git ownership boundary and may point to the same file on portable installs. Operators are responsible for backing up and propagating reviewed catalog changes between machines.

A model is exposed from `/v1/models` only when its provider is enabled and has the required local config/secrets in `config/config.yaml` or provider environment variables. Missing providers do not block startup; requests for catalog models whose provider is unavailable return a clear `provider_not_configured` / `provider_disabled` error. Connecting a provider is optional: the admin UI and `/admin/api/validation` show a provider with no API key (or `enabled: false`) as not connected (or disabled) rather than as a configuration issue. Only a connected provider that is broken, such as one with an unreadable `api_key_file` or no base URL, needs attention.

Databricks is optional and disabled/unconfigured on this machine. A work machine can enable Databricks model serving with Git-ignored catalog/config or environment variables (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`, optional `DATABRICKS_SERVING_BASE_URL`) without changing repository-owned files.

## Image input

A model receives images only when its catalog entry declares `vision: true`.
For a text-only model the gateway replaces each image with the note
`(image omitted: model does not support images)` and serves the request, on
all three endpoints, so an image left in a conversation's history never makes
later turns fail. The model sees the note and can tell the user it cannot look
at the image. Pi already does the same before sending, with the same wording.

Consumer profiles send image requests to `routes.vision`, which must name a
native vision model; a profile without one sends them to its text route,
images replaced the same way. Catalog `composite` entries are no longer
supported; any remaining entry is reported unavailable with reason
`unsupported_composite`.

The gateway once had image helpers, where a vision model described images for
a text-only one (`GATEWAY_VISION_FALLBACK`, `GATEWAY_VISION_FALLBACK_LOCAL`,
`GATEWAY_VISION_FALLBACK_CLOUD` and their mode and limit settings). They were
removed: startup logs a warning when any of these is still set and otherwise
ignores it, and `model-gateway install` drops them from the LaunchAgent.

## Optional federation

Nodes may import direct routes from explicitly configured peer gateways. Add a
`federation:` block to the gitignored `config/config.yaml`; no deploy-time
secrets or node-specific routes belong in the repository. Imported IDs are
always namespaced as `<owner_node>/<direct_model_id>`, local routing wins, and
imports are never included in downstream catalog exports.

Startup loads the atomic last-known-good cache, performs an initial peer catalog
refresh, and starts periodic refreshes. The default cache is
`config/federation-cache.json` (Git-ignored). Service shutdown cleans up the
refresh task. An authenticated, write-enabled `POST /admin/api/reload`
reconfigures federation after manual config edits; there are no federation
admin write APIs. See [federation.md](federation.md) for the full config,
security, discovery, and forwarding contract.

## Downstream catalog exports

`scripts/export_catalogs.py` renders the downstream alias catalog from the same
merge the router uses (`model-info.json` + the `config.yaml` `models:` overlay,
overlay wins on id clash):

- `exports.model_aliases` → for example
  `~/Library/Application Support/model-gateway/model-aliases.json`, the **public
  contract** consumed by Pi-side renderers (`pi-shared/bin/pi-catalog`) and any
  other tool that needs the model catalog.

Pi-specific artifacts (Pi `models.json` and `pi-launchers.zsh`) are NO LONGER
rendered by the gateway — they live in `pi-shared/bin/pi-catalog`, which reads
the alias file. The gateway stays generic (no Pi config-schema knowledge).

Exports are configured in the gitignored `config.yaml`. A config created by
`model-gateway install` enables `exports.model_aliases` at
`~/Library/Application Support/model-gateway/model-aliases.json`, and
`endpoint.json` publishes that path to consumers. Machines that don't need an
alias file remove the `exports:` section and the generator is a no-op.
Generation runs on gateway start (`src/server.py` lifespan), on
`/admin/api/reload`, and after every admin provider/model save or delete; drift
is checked with `scripts/export_catalogs.py --check`. Only aliased models are
exported. With no aliased model left, the previous file is kept (the generator
never publishes an empty alias catalog) and admin responses report the export
as `skipped` or `failed`.

The runtime refuses to start with an empty catalog unless `model-info.json`
sets `"allow_empty": true`. Only `model-gateway install` writes that marker, for
a fresh machine; it stays until removed by hand, and bundle imports drop it so
an imported catalog must contain models.

On machines that run a local oMLX service, a machine-local `fan_out_settings.py`
(kept in deployment shared state, outside this repository — see
[deployment-dev-server.md](deployment-dev-server.md)) owns the oMLX-local
concerns (`~/.omlx/model_settings.json` sync + oMLX restart) but no longer
generates aliases itself — it delegates to `export_catalogs.py --aliases-out`,
so a manual `fan_out` run stays consistent with the gateway-generated catalog.

The catalog path is resolved directly from `MODEL_GATEWAY_MODEL_INFO` (or the
checkout-local `model-info.json` default); there is no tracked runtime catalog
or compatibility symlink.

## Pi launcher integration

Fresh installs already export the alias catalog (see above); an existing
config can add it explicitly:

```yaml
exports:
  model_aliases: ~/Library/Application Support/model-gateway/model-aliases.json
```

The gateway regenerates that generic alias file on startup. Render Pi-specific artifacts separately with `pi-shared/bin/pi-catalog`; generated launchers define `pi-restart model-gw`, which now delegates to the portable `model-gateway restart` command when available and falls back to `server-ci restart --model-gw` on the maintainer's dev-server install. Pi-owned generated artifacts should live under `~/.pi/` (for example, `~/.pi/generated/pi-launchers.zsh`), never under this repository or a model-gateway runtime directory.

Image input follows `vision: true`. Pi replaces images with a note for text-only models before sending, as the gateway does for other clients ([Image input](#image-input)). The exporter no longer writes `pi.image_input` and drops the field from catalog entries that still set it.
