# TetraLatency

Compare model API latency in a terminal or export one round as JSON. Each row shows a provider and model, the median of its last five successful requests and the latest status.

![TetraLatency offline demo with six simulated models, five successful probes and one timeout](https://raw.githubusercontent.com/TetraXP/TetraLatency/main/assets/preview.png)

## Run it

Python 3.10+ is the only runtime the dashboard needs. The optional `tlate` launcher uses Node.js 18+. No pip packages or curses bindings are required.

```sh
git clone https://github.com/TetraXP/TetraLatency.git
cd TetraLatency
python tlate.py --demo
```

Or install the command from the checkout.

```sh
npm link
tlate --demo
tlate --demo --json
```

Use `python3` if that is your interpreter name. Set `TLATE_PYTHON` to an executable path to override launcher discovery.

## Measure a provider

`tlate` runs offline by default, with synthetic timings and no credentials. `--list` contacts the provider for its model catalog. **`--live` sends chat requests that may incur charges.**

```sh
tlate --list --provider groq
tlate --live --provider groq --limit 1 --once
tlate --live --model groq/MODEL_ID --model openrouter/ORG/MODEL_ID --json --no-cache
```

Replace the model IDs with names available to your account. The first slash separates provider from model. Exact selections skip discovery, including price and modality filters. Use `--model` if your key lacks catalog access.

| Option | Behavior |
| --- | --- |
| `--provider NAME` | Repeat to restrict discovery. The default uses all configured providers. |
| `--model NAME/ID` | Select up to 100 explicit models with `--live`. |
| `--limit N` | Probe the first N models alphabetically per provider (1–100, default 2). `--list` ignores this limit. |
| `--workers N` | Concurrent requests, 1 to 15. Defaults to 4. |
| `--timeout SEC` | Socket timeout in seconds, greater than 0 and at most 120. Defaults to 12. |
| `--once` | One fresh round, including models on cooldown. Automatic with redirected output. |
| `--json` | One round, with `mode`, `results` and provider-level `errors`. |
| `--no-cache` | Skip disk history. Combine with `--once` to isolate one measurement. |

In a single round, exit 0 means success, 1 means a provider or probe failed, and 2 means invalid input or a local error. Failed rows stay in the output. The simulated timeout in demo mode still exits 0. Quitting the interactive dashboard with Q or Esc returns 0 even if a probe failed.

## Credentials

Export keys for the providers you use. Environment variables take precedence over API-key entries in `$XDG_DATA_HOME/opencode/auth.json` (default `~/.local/share/opencode/auth.json`). OAuth refresh tokens are ignored.

| Provider | Variable |
| --- | --- |
| NVIDIA NIM | `NVIDIA_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Google | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| Codestral | `CODESTRAL_API_KEY` |
| Cerebras | `CEREBRAS_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Cohere | `COHERE_API_KEY` |

Discovery reads the first page of the catalog and filters out common non-chat models. OpenRouter discovery requires zero listed prompt and completion prices. Check billing and quotas with your provider.

## Dashboard

| Key | Action |
| --- | --- |
| Up / Down | Select a model |
| / | Filter by provider or model. Enter accepts and Esc clears. |
| Tab | Sort by median, model name, context or provider |
| F5 | Send a fresh probe for the selected model in live mode |
| Enter, then Y | Confirm a config update in live mode |
| Q / Esc | Exit when outside the filter |

### Changing the selected model

Confirm with **Enter**, then **Y**. Check that OpenCode supports the provider and model ID first.

- By default, only `model` changes in `$XDG_CONFIG_HOME/opencode/opencode.json` (normally `~/.config/opencode/opencode.json`).
- With `--config ~/.opencode/oh-my-opencode.json`, confirmation changes the model for **every agent and category** in that file.

The file must already exist and contain valid JSON. To undo a change, restore the timestamped `.bak` file saved alongside it.

## What the numbers mean

A probe sends “Hi” with a one-token output limit. The timer includes connection setup, the full non-streaming response and JSON decoding. It cannot measure time to first token or sustained throughput. Only replies with nonempty text enter the median. Some models reject the one-token limit or use it for reasoning and return no text. The latter appear as `no completion`.

History lives in `~/.cache/tetralatency/history-v2.json` or under `XDG_CACHE_HOME`. Older unqualified model histories are ignored because two providers may serve the same ID. The interactive sampler waits an hour between attempts per model, or 24 hours for Google and Cohere. A failed attempt updates status without entering the median.

## Test

```sh
python -m unittest discover -s tests
npm test
```

Tests use fixtures and temporary config files. No provider keys required.

[MIT](LICENSE)
