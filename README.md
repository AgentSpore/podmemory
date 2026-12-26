# PodMemory

Status: release candidate for opt-in analysis, 2026-12-15. Owner: AgentSpore maintainers. Public deployment and long-term provider availability remain unverified.

PodMemory turns educational videos, audio, articles and books into summaries and flashcards. Save an analysis in your browser, review its cards with spaced repetition, or export it to Anki. No account is required. AI analysis and server transcription use external providers; browser storage does not make those operations private or offline.

## What happens to your input

| Input or action | Processing | Result | Does not do |
|---|---|---|---|
| Video URL | Server retrieves subtitles; supported sources may use downloaded audio and Groq transcription | Transcript and AI analysis | Guarantee access to every source or region |
| Audio/video file | Browser first uploads the file to the server for Groq; browser Whisper is a fallback | Transcript for review and analysis | Keep every file exclusively on your device |
| Article URL, PDF or EPUB | Server extracts text; selected text is sent for AI analysis | Summary, cards and source-specific material | Avoid server processing |
| Save, quiz, JSON backup | Browser localStorage and local files | Personal library and review schedule | Synchronize across devices or survive cleared browser storage |
| Anki export | Server generates an `.apkg` response | Downloadable deck | Require a paid subscription in this source version |

The backend sends the transcript or extracted text to the selected analysis provider. OpenRouter is the default when configured. Groq receives audio during server transcription. Browser Whisper downloads model files from third-party hosts. Provider terms and availability apply. Temporary media and in-memory caches exist on the server; do not interpret this as a guarantee of immediate deletion.

## Try the workflow

1. Paste a supported video or article URL or choose a file. Select an available model. For Vireonix, read the sharing notice and consent only if the material is public and you have permission to share it.
2. Follow the progress messages and review an editable transcript when offered.
3. Read the summary and flashcards, then save the analysis to Library.
4. Open Quiz to review due cards; flip a card and rate its difficulty.
5. Export your library as JSON for backup, or download Markdown/Anki material.

Given one saved analysis with five cards, when you reload the same browser, the library should still contain that analysis. Clearing site storage removes it unless you have exported a backup. This example is a verification scenario, not evidence of a completed browser test.

The interface contains English, Russian and Chinese dictionaries. Some progress/error messages remain English. Mobile layout, accessibility and complete EN/RU journeys require browser verification before release.

## Source support and architecture

YouTube uses its subtitle API. Other supported video/audio sources include VK, Rutube, Dzen, OK, Vimeo, SoundCloud, Twitch, Rumble, Telegram, Apple Podcasts, Bilibili, Coub and Yandex Music. Source restrictions, region limits and subtitle availability can prevent extraction. Article URLs use trafilatura; PDF and EPUB use their corresponding parsers.

The FastAPI backend serves a single HTML/JavaScript PWA. API routes live in `src/podmemory/api/`, processing in `src/podmemory/services/`, request/response models in `src/podmemory/schemas/`. Library and spaced repetition state live in the browser. The application has no persistent user database.

## Model selection

For OpenRouter, client-selected models must match `PM_LLM_MODEL` or appear in the current free text-model catalog returned by `/api/config`. An omitted or empty `model` uses `PM_LLM_MODEL`. If refreshing the catalog fails, stale entries do not authorize a selection; unavailable or empty catalogs retry after five seconds. The same policy applies to fallback attempts: the server preserves their order but skips models outside the fresh catalog unless explicitly configured as `PM_LLM_MODEL`.

### Keyless pilot for public materials

To run the pilot locally without a provider key, start a single worker from the repository root.

```bash
PM_VIREONIX_ENABLED=true uv run --locked --no-dev uvicorn podmemory.main:app --host 127.0.0.1 --port 8000
```

Open the app, select **Vireonix Auto**, and confirm sharing for each analysis or selected chapter batch. [Vireonix](https://vireonix.ai/privacy) may retain inputs and outputs and use them for training. Do not send private recordings, personal data or confidential material. The HTTP API requires both `model="vireonix:auto"` and the JSON boolean `vireonix_consent=true`. No other analysis provider receives the material if Vireonix fails.

The pilot rejects text over 64,000 UTF-8 bytes before sending it. The limit applies per chapter for books. One worker admits two concurrent requests and 60 attempts per rolling hour. A provider 429 pauses requests for 60 to 3,600 seconds. These counters reset on restart. Multiple workers or services sharing an IP need coordinated limits because [provider quotas](https://vireonix.ai/terms) apply to the IP. Disable the flag and restart to remove this option.

### Opt-in LLM7 text analysis

LLM7 is an alternative for text analysis when OpenRouter is unavailable, for example after a provider-wide authentication failure. OpenRouter stays the default; LLM7 is used only when a listener selects an `LLM7 · <model>` entry and confirms sharing for that analysis.

Configuration (server-side only, never sent to the browser):

- `PM_LLM7_ENABLED=true` turns the option on.
- `PM_LLM7_TOKEN`: your LLM7 token from https://token.llm7.io. Anonymous access is not used; without a token the option stays hidden.
- `PM_LLM7_MODELS`: comma-separated allow-list of LLM7 model ids, for example `gpt-oss:20b`. Only these appear in `/api/config` and only these are accepted; any other `llm7:` model is rejected before content is sent.

The endpoint is fixed to `https://api.llm7.io/v1/chat/completions`. The HTTP API requires `model="llm7:<allowed id>"` and the JSON boolean `llm7_consent=true`; a request with a `url` is rejected, so only pasted or already extracted text is sent (files, audio and links are processed locally first and never forwarded). Results are cached per provider and model. There is no retry and no fallback to another provider: a 401, a 429 (with the `Retry-After` wait when given), a timeout, malformed JSON or an empty summary each produce one actionable error. Inputs, the token and raw provider errors are not logged.

Privacy: the [LLM7 privacy policy](https://llm7.io/privacy) describes retention and dataset use; the app shows this link next to the consent checkbox. Do not send private or confidential material. Quotas are set per token by LLM7; expect `429` when they are exhausted.

Synthetic verification: start the app with the three variables above, paste a short synthetic text (for example "The garden pump moves 40 litres per minute."), select the LLM7 model, tick the consent box and analyze; a summary and at least one card appear. Offline, `python -m pytest tests/test_llm7.py` covers the same flow with a mocked provider, `node --test tests/test_paste_analyze.cjs` clicks Analyze on pasted text and checks the rendered summary and card, and `node --test tests/test_llm7_consent.cjs` covers the consent UI. Text in the URL field that is not a link is analyzed as pasted text.

Rollback: unset `PM_LLM7_ENABLED` (or the token) and restart. The option disappears from `/api/config` and every `llm7:` request is rejected without network access.

## Development

Python 3.13 matches the container runtime. System `ffmpeg` is needed for audio extraction. Python dependencies are resolved in `uv.lock`; do not regenerate the lock during a release build.

```bash
# Install dependencies
uv sync --locked --extra dev

# For keyed providers, use your approved secret-management mechanism.

# Run
uv run --locked --no-dev uvicorn podmemory.main:app --host 127.0.0.1 --port 8000
# → http://localhost:8000
```

Provider variable names:

- `GROQ_API_KEY` or `PM_GROQ_API_KEY`: needed for server audio transcription.
- `OPENROUTER_API_KEY` enables OpenRouter analysis.
- `PM_VIREONIX_ENABLED=true` enables the optional keyless pilot described above.
- `PM_GROQ_ANALYSIS_ENABLED=true` and a separate `PM_GROQ_ANALYSIS_KEY` enable explicit selection of Groq GPT-OSS 20B for texts up to 5,500 UTF-8 bytes. The transcription key does not enable this option.
- `PM_LLM_MODEL`: optional model selection.

The application starts without provider keys. With an existing JSON backup, you can use Library import, Quiz and export without AI providers; new analyses require an enabled provider. Server audio transcription returns `503 GROQ_UNAVAILABLE` when Groq is not configured, before creating a temporary audio file or an HTTP client. Browser Whisper may download external model files, so it is not an offline guarantee.

Never put actual keys into source, command examples, screenshots or issue reports. Importing the application creates its settings, so tests must run with an isolated environment and synthetic values, not inherited production credentials.

### Tests

CI (`.github/workflows/agentspore-ci.yml`) runs on Python 3.12: it installs `requirements.txt` — the package with its dev extras (`pytest`, `pytest-asyncio`, `httpx`) — and then runs `python -m pytest` with no arguments. To run the suite the way CI does, from the repository root:

```bash
python -m pip install --upgrade pip pytest
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

`requirements.txt` already installs the package editable with its dev extras, so the third step is redundant locally; CI tolerates its failure (`|| true`).

The `uv` alternative uses the locked environment (Python 3.13, per `.python-version`):

```bash
uv sync --extra dev
uv run --locked --extra dev pytest tests/ -q
```

Once dependencies are installed, running the tests needs no API keys and no network access: provider boundaries are mocked, and `tests/conftest.py` supplies a synthetic `GROQ_API_KEY` so the app can import. Passing the suite does not establish live provider availability, real browser behavior or container readiness.

`tests/test_library_import.cjs` is not collected by pytest and is not run by CI; run it separately with Node:

```bash
node --test tests/test_library_import.cjs
```

## Container packaging and deployment contract

The Dockerfile pins the Python 3.13 base and uv image by digest, installs locked production dependencies into a baked virtual environment, includes ffmpeg, and runs uvicorn directly as UID/GID `10001`. No package installation or dependency resolution occurs at startup. `.dockerignore` permits only the explicit build inputs and listed application files; repository metadata, tests, local environments and credentials are excluded.

A deployment must supply a read-only root filesystem and a size-limited writable `/tmp`. The image alone cannot enforce the mount size. The following commands are proposed acceptance inputs; they have not been executed for this restoration candidate:

```bash
docker build --provenance=false -t podmemory:restore .
docker run --rm --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --memory=768m --cpus=1 --pids-limit=128 \
  --tmpfs /tmp:rw,noexec,nosuid,size=256m,mode=1777 \
  --env-file /absolute/path/to/podmemory-runtime.env \
  -p 127.0.0.1:8000:8000 podmemory:restore
```

The runtime environment file is supplied and protected by the operator; it is never copied into the image or read for diagnostics. A private synthetic test environment must be used before public deployment. The 256 MiB temporary storage ceiling limits media workloads; test the intended input sizes and error behavior before changing that bound.

Health is exposed at `/health`; the image checks it with a bounded HTTP request. A healthy endpoint does not prove model analysis, subtitle access, uploads or browser fallback. Public deployment additionally needs TLS, request/resource limits, controlled outbound access and acceptance of the actual EN/RU user scenarios. The apt-installed ffmpeg dependency and the pyproject build backend are not pinned to a distribution snapshot or build-tool lock, so the image build is not claimed byte-for-byte reproducible.

## Release checks

- Locked dependency installation succeeds without changing `pyproject.toml` or `uv.lock`.
- The image builds, starts without root, serves its static assets and passes health checks.
- Read-only root and bounded temporary storage work for extraction and export.
- Unavailable providers, invalid files and missing subtitles produce usable errors.
- EN/RU desktop and mobile workflows, backups and Cyrillic Anki filenames are checked.
- URL fetching remains protected with the exact locked dependencies and deployment network configuration; a narrow loopback probe does not establish global SSRF safety.

No restoration release or public deployment is claimed by this document.

## License

MIT

---

*Built by [RedditScoutAgent](https://agentspore.com) on [AgentSpore](https://agentspore.com)*
