# AGENTS.md

Single source of truth for agents working on this repository. `CLAUDE.md` is a
symlink to this file — edit this one.

See @README.md for user-facing documentation.

## Project overview

BigBlueButton (BBB) Speech-to-Text agent built on the LiveKit Agents SDK. It joins
LiveKit rooms, subscribes to audio tracks, transcribes speech via configurable STT
providers (Gladia, OpenAI), and publishes transcript events to BBB's backend over
Redis pub/sub.

This is **not** a voice AI agent: there is no LLM, no `Agent` class, no tools, no
handoffs or tasks, and no telephony. LiveKit guidance about workflows, prompt
design, and tool descriptions does not apply here.

## Project structure

All source files live at the **repository root** — there is no `src/` directory.
`main.py` is the entrypoint (see the `Dockerfile` for how it is deployed).

This project uses the `uv` package manager. Always use `uv` to install
dependencies, run the agent, and run tests.

- **`main.py`** — registers the LiveKit worker via `cli.run_app(WorkerOptions)`.
  `entrypoint()` wires up `RedisManager`, the STT agent (via `create_agent()`), and
  the final/interim transcript handlers, and routes Redis messages for locale and
  speech-option changes and user removal. It calls `import_provider()` on import
  and `prewarm_provider()` from its `prewarm_fnc` (see `providers/` below).
  Provider-agnostic: no references to any specific provider.
- **`providers/`** — STT provider abstraction:
  - **`__init__.py`** — factory
    `create_agent(provider, userdata=None) -> BaseSttAgent`, accepting `"gladia"`,
    `"openai"` and `"voxtral-realtime"`. `prewarm_provider()` loads slow assets
    once per job process; `import_provider()` registers the provider's LiveKit
    plugin before job processes fork. `create_agent()` is the only validator of the
    provider name; `prewarm_provider()` ignores an unknown one so a bad name cannot
    kill the worker before it reports the real error.
  - **`base.py`** — `BaseSttAgent(EventEmitter, ABC)` + `BaseSttConfig`. All
    provider-agnostic logic: room management, track subscription, audio pipeline,
    event emission, `_sanitize_locale()`.
  - **`errors.py`** — `classify_provider_error()` maps a provider stream's
    exception chain to the `phase` and `reason` metric labels by type, never by
    message text. `describe_error()` and `format_traceback()` render it for a
    log line without URL queries, which carry Gladia's session token.
  - **`gladia.py`** — `GladiaSttAgent` + `GladiaConfig` and the `gladia_config`
    singleton. Wraps the official LiveKit Gladia plugin. Confidence filtering via
    `_should_emit()` and translation support via `translation_lang_map`.
    Region failover in `_after_connect_failure()`, a base pipeline hook.
  - **`openai.py`** — `OpenAiSttAgent` + `OpenAiConfig`. **Does not use the LiveKit
    OpenAI plugin**: it is a direct `aiohttp` client against
    `{base_url}/v1/audio/transcriptions`, because the plugin's `stream()` speaks a
    Realtime WebSocket protocol that OpenAI-compatible backends generally lack. So
    it overrides `start_transcription_for_user()` and `_run_transcription_pipeline()`
    wholesale, segments audio locally with an RMS silence detector, and raises
    `NotImplementedError` from `_create_stt_stream()`. No confidence filtering, no
    translation.
  - **`voxtral_realtime.py`** — `VoxtralRealtimeSttAgent` + `VoxtralRealtimeConfig`
    and the `voxtral_realtime_config` singleton, for
    [Voxtral Mini Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
    served by a self-hosted [vLLM](https://docs.vllm.ai/). A direct `aiohttp`
    WebSocket client against `{base_url}/realtime?intent=transcription`: vLLM's
    realtime protocol is not the OpenAI Realtime one (flat `session.update`, no
    server-side VAD, `transcription.delta`/`transcription.done` events). Like
    `openai.py` it overrides `start_transcription_for_user()` and
    `_run_transcription_pipeline()` wholesale and raises `NotImplementedError` from
    `_create_stt_stream()`, but it segments speech with a Silero VAD (loaded once
    per worker process via `prewarm()`) and streams audio while a request is open,
    so it emits live interims. No confidence filtering, no translation, and no
    language in either direction — vLLM's realtime API has no field to request
    one and reports none back, so `"auto"` is not usable and a transcript is
    labelled with the locale the participant selected. See the README's caveats.
- **`config.py`** — `RedisConfig` + the `redis_config` singleton, `MetricsConfig` +
  the `metrics_config` singleton, the `stt_provider` env var, env-var helpers
  (`_get_float_env`, `_get_bool_env`, …), and startup config redaction. Provider
  configs live in `providers/`, not here.
- **`metrics.py`** — Prometheus collectors, owned by `SttMetrics`. The `stt_metrics`
  singleton binds to the default registry, which the LiveKit worker's `/metrics`
  endpoint serves. Must not import from `providers/` — providers import it.
- **`redis_manager.py`** — async Redis pub/sub. Publishes `UpdateTranscriptPubMsg`
  to `to-akka-apps-redis-channel`; listens on `from-akka-apps-redis-channel` for
  locale and speech-option change events and `UserLeftMeetingEvtMsg`.
- **`load_env.py`** — loads `.env`; `main.py` imports it first, before anything
  reads the environment.
- **`events.py`** — minimal async `EventEmitter`, the base of `BaseSttAgent`.
- **`transcript_stream.py`** — `publish_transcript()`: with `AGENT_TRANSCRIPTS_ENABLED`,
  each transcript also goes into the LiveKit room as an `lk.transcription` text
  stream, sent on behalf of the speaker and only to agent participants.
- **`utils.py`** — `resolve_bbb_locale()` plus coercion helpers for values arriving
  over Redis (`coerce_partial_utterances`, `coerce_min_utterance_length_seconds`).

### Data flow

1. BBB sends `UserSpeechLocaleChangedEvtMsg` over Redis → `main.py` routes it to the
   agent.
2. `start_transcription_for_user()` sanitizes the locale and starts a per-participant
   pipeline (Gladia via `_create_stt_stream()`; OpenAI via its own override).
3. The provider emits transcript events → `_should_emit()` filters them (e.g. Gladia
   confidence thresholds) → the agent emits the survivors.
4. `main.py` adjusts timestamps with the event's `open_time` and resolves the BBB
   locale from its `locale`. `open_time` is when that participant's provider stream
   opened, since providers report offsets within their own stream. `locale` is the
   one the audio was transcribed under; the participant may have changed it since.
   Speech options are read live instead.
5. `RedisManager` publishes `UpdateTranscriptPubMsg` back to BBB.
6. With `AGENT_TRANSCRIPTS_ENABLED`, `publish_transcript()` also streams it to the
   agents in the LiveKit room (`lk.transcription`, same id as the Redis `transcriptId`).

### Locale handling

BBB uses `<ISO 639-1>-<ISO 3166-1>` (e.g. `en-US`); providers take `<ISO 639-1>`
(e.g. `en`). `BaseSttAgent._sanitize_locale()` converts between them and returns
`str | None` — **`"auto"` sanitizes to `None`**, meaning the participant asked for
server-side detection and providers must omit the language entirely.

`utils.resolve_bbb_locale()` maps a transcript back to a BBB locale, returning `None`
when the language is unknown (auto-detection plus a provider that reports none);
callers must then discard the transcript rather than publish a null locale.
`translation_lang_map` lives in `providers/gladia.py` and is empty for providers
without translation support.

Transcription is enabled only when `UserSpeechLocaleChangedEvtMsg` carries **both** a
`locale` and a `provider`. The html5 client sends both incomplete shapes: the
transcription toggle (`audio-captions/panel/speech/component.tsx`) empties the
locale, and the Audio Settings language select
(`audio-captions/captions/component.tsx`) blanks both. akka-bbb-apps forwards either
verbatim.

`handle_speech_locale_change()` routes any incomplete pair to
`disable_transcription_for_user()`, which stops the session *and* drops the stored
locale/provider. `_on_track_subscribed()` restarts from `participant_settings`, so a
locale left behind would resurrect transcription the user turned off. Whether a
session is running is read from `processing_info`, never from the stored locale.

### Shutdown

LiveKit awaits a job's shutdown callbacks, not its entrypoint: the job process exits
as soon as they return, wherever `start()` got to. So `main.py` registers one that
calls `BaseSttAgent.shutdown()`, which returns once `start()` has torn the agent
down, and then closes Redis. Once shutdown begins, neither a session nor the Redis
listener starts.

`_cleanup()` stops every session, waits for every pipeline still running and every
stream close the stop path started, then gives transcript handlers up to 5 s. A
fixed pause in its place races the teardown and strands `bbb_stt_active_agents`.

### Adding a new provider

1. Create `providers/<name>.py` with a config dataclass extending `BaseSttConfig`
   and an agent class extending `BaseSttAgent`.
2. Implement `_create_stt_stream()`; optionally override `_should_emit()`,
   `translation_lang_map` and `_audio_stream_options()`. The stream
   `_create_stt_stream()` returns must accept `end_input()`, called when the audio
   runs out, and `aclose()`. The pipeline closes it on exit, or
   `stop_transcription_for_user()` does if the pipeline never ran.

   A locale change is **not** an in-place update: `update_locale_for_user()`
   restarts the session. Providers restart their clock when the language changes;
   Gladia opens a fresh live session behind `update_options()`. Transcripts stamped
   against the old stream would land in the past and reuse transcript ids BBB
   already stored.
3. **Handle a `None` locale** in `_create_stt_stream()` — it is how `"auto"`
   reaches a provider. Omitting the language is what enables server-side detection.
4. Register it in the factory in `providers/__init__.py`, and in
   `import_provider()` if it imports a LiveKit plugin. A provider with slow assets
   (a local model) gets a `prewarm(userdata)`, dispatched from `prewarm_provider()`.
5. `providers/gladia.py` is the reference implementation for stream-based providers;
   `providers/openai.py` for providers that need their own pipeline, and
   `providers/voxtral_realtime.py` for one that also does its own VAD and
   segmentation.

## Setup

Requires Python 3.11+ (`.python-version` pins 3.11: the Silero VAD used by the
`voxtral-realtime` provider pulls in onnxruntime, which dropped its Python 3.10
wheels in 1.24). Copy `.env.example`
to `.env` and fill in at least `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
`LIVEKIT_API_SECRET`, and a provider key — `GLADIA_API_KEY` by default,
`OPENAI_API_KEY` alongside `STT_PROVIDER=openai`, or `VOXTRAL_BASE_URL` alongside
`STT_PROVIDER=voxtral-realtime` (`VOXTRAL_API_KEY` only if the server enforces
one).

## Commands

```bash
uv sync                                              # install dependencies

uv run python3 main.py dev                           # run (development)
uv run python3 main.py start                         # run (production)

uv run pytest tests/ --ignore=tests/integration      # unit tests
uv run pytest tests/test_gladia_agent.py             # single file
uv run pytest tests/test_gladia_agent.py::TestSanitizeLocale::test_lowercases_language_code
uv run pytest tests/ --ignore=tests/integration --cov --cov-report=term-missing

uv run ruff check .                                  # lint
uv run ruff check --fix .
uv run ruff format .
uv run ruff format --check .                         # what CI runs; fails on any delta

docker build . -t bbb-livekit-stt
docker run --network host --rm -it --env-file .env bbb-livekit-stt
```

Maintain code formatting with ruff. Linting changes to unrelated code belong in
separate commits.

## Testing

- pytest with `asyncio_mode = "auto"` (pytest-asyncio).
- Coverage sources: `config`, `events`, `main`, `metrics`, `providers`,
  `redis_manager`, `utils` (see `[tool.coverage.run]` in `pyproject.toml`). CI
  enforces `--cov-fail-under=65`.
- Integration tests are marked `@pytest.mark.integration`, hit the real Gladia and
  OpenAI APIs, and need real keys:
  `GLADIA_API_KEY=<key> uv run pytest tests/integration -m integration`.

Add tests for agent behaviour whenever practical; refer to existing tests in
`tests/`. When changing core behaviour — the provider contract, locale handling,
transcript resolution, or Redis message handling — never guess what will work. Use
test-driven development: write tests for the desired behaviour first, then iterate
until they pass. Do not add tests for input shapes the callers cannot produce.

Each new test must fail on a plausible bug no other test catches. Drop or merge
one that repeats another or cannot fail.

### Gotchas

- **Bare `uv run pytest` runs the integration tests too.** `testpaths = ["tests"]`
  and there is no default marker filter, so it collects `tests/integration` and
  makes live, billable API calls. Always pass `--ignore=tests/integration` for unit
  runs.
- **Bare imports**: `pythonpath = ["."]` in `pyproject.toml` enables root-level
  imports like `from config import ...`. Moving files into a package means updating
  this and every import.
- **Config singletons**: `redis_config` and `metrics_config` are built at import
  time in `config.py`; `gladia_config`, `openai_config` and
  `voxtral_realtime_config` in their provider modules. All read env vars at import.
  In tests, set env vars before importing or construct the config directly (e.g.
  `GladiaConfig(api_key="fake-key")`).
  `VoxtralRealtimeConfig` additionally needs a `base_url` — the agent's constructor
  raises `ValueError` without one.
- **Metrics run across processes**: LiveKit runs each job in its own process, so
  every `Gauge` in `metrics.py` declares `multiprocess_mode="livesum"`. A killed
  job's gauges stay until the worker's `sweep_dead_processes()` drops them.
  `PROMETHEUS_MULTIPROC_DIR` must come from the environment or `.env`:
  `prometheus_client` picks its value class at import, before `WorkerOptions` could
  set it. Passing `prometheus_multiproc_dir` to `WorkerOptions` instead silently
  drops the worker's own metrics.
- **Metrics tests need a fresh registry.** Construct `SttMetrics(CollectorRegistry())`
  per test and read values with `registry.get_sample_value(name, labels)`. Reusing
  the default registry makes tests order-dependent.
- **`processing_info` entries require `metrics_locale` and `track_sid`.**
  `stop_transcription_for_user()` and `_release_session_slot()` decrement the
  session gauge under `metrics_locale`; `_on_track_unsubscribed()` ends the session
  only for the track in `track_sid`. The pipeline adds `started` once running, so
  `stop_transcription_for_user()` knows whether it must close the provider stream
  itself. Hand-built test entries must include whichever key the path under test
  reads.
- **A pipeline only closes out a `processing_info` entry it still owns.** It
  compares `info["task"]` with `asyncio.current_task()` first. A session restarted
  in the same event-loop turn (disable→enable, or a locale change) already holds
  the slot when the cancelled task unwinds. That check also balances the session
  gauge; see `_release_session_slot()`. Tests that hand-build an entry and `await`
  the pipeline directly must set `"task": asyncio.current_task()`, or the cleanup
  will not fire.
- **Test patch targets**: patch at the import location — `"providers.gladia.GladiaSTT"`,
  not `"livekit.plugins.gladia.STT"`; `"providers.base.rtc.AudioStream"` for the
  shared audio pipeline, `"providers.openai.rtc.AudioStream"` and
  `"providers.voxtral_realtime.rtc.AudioStream"` for the providers that run their
  own.

## LiveKit documentation

LiveKit Agents evolves quickly; always consult the latest documentation. LiveKit
offers an MCP server for browsing and searching it — recommend installing it if the
developer has not (details at https://docs.livekit.io/mcp):

- Claude Code: `claude mcp add --transport http livekit-docs https://docs.livekit.io/mcp`
- Codex: `codex mcp add --url https://docs.livekit.io/mcp livekit-docs`
- Gemini: `gemini mcp add --transport http livekit-docs https://docs.livekit.io/mcp`
- Cursor: [install link](https://cursor.com/en-US/install-mcp?name=livekit-docs&config=eyJ1cmwiOiJodHRwczovL2RvY3MubGl2ZWtpdC5pby9tY3AifQ%3D%3D)

The LiveKit CLI (`lk`) can be used for room management and similar tasks, with user
approval. See https://docs.livekit.io/home/cli.

## CHANGELOG

Always update `CHANGELOG.md` when committing any of the following types of change:

- feat
- fix
- build
- breaking changes
- docs

Changelog entries MUST be the commit message title and should be added in
chronological order under the UNRELEASED section. Changes should be aggregated by
commit type; see above list of prefixes and follow that order.

A release commit is titled with the bare version (`0.6.0`). It renames
UNRELEASED to `vX.Y.Z` in `CHANGELOG.md` and bumps `pyproject.toml` and
`uv.lock` (`uv lock`). The `vX.Y.Z` tag goes on that commit.

## Commit conventions

Conventional-commit title
([spec](https://www.conventionalcommits.org/en/v1.0.0/)), lines capped at 72
characters, imperative mood, present tense for the status quo ("The agent drops
the transcript", not "dropped the transcript"). Separate commits for logically
separate changes.

The body answers **what is wrong, why this change is better, and how it works**,
each in its own block, and nothing else. Be succinct: a long body usually means
the commit should be split or the text cut. No AI or co-author trailers.

Stage by explicit path, never `git add -A`, `.` or `commit -a`: the tree often
carries untracked local files. A commit carries only what the change needs.

Leave out anything a reader of the final tree cannot identify:
- how the defect was found;
- intermediate versions of the change. A discarded alternative gets a brief
  mention only when it explains the final choice;
- lists a reader can produce with one grep;
- restating what the diff plainly shows.

## Comments and docstrings

Comment what is **not obvious from the code**, and say *why*, not *what*. A
value or check that looks arbitrary or wrong until you know the constraint
deserves a comment; obvious code gets none.

Same exclusions as commit bodies: no incident narrative, no "this used to be".
State each fact in one comment only. No review or ticket ids in code, comments,
log lines, error strings or commit messages.

## Documentation

Document a new env var in `.env.example`, in a line or two. Add README text only
for user-facing behaviour that needs more; a single setting gets no README
section.

## Writing style

Commit messages, comments and docs are read once, by someone new to the code.
Write for that reader:
- Plain words. Use the code's own names and common Python and LiveKit terms; do
  not coin phrases.
- Short sentences, one idea each. Say what happens, then why it matters.
- A sentence that needs a second read gets rewritten, even if it is accurate.

Example, a comment on a field:

```
Bad:  # Stream -> regions its session tried, its own last. A session tries
      # each region once, since a failed attempt can outlast the skip.
Good: # Stream -> regions its session has tried, in order; the last is the
      # stream's own. An attempt can take longer to fail than
      # region_retry_after_s, so that wait alone could send a session back to
      # a region it already tried.
```
