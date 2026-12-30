# TetraLatency

Compare model API response times in a terminal or emit JSON for a script. Each row represents a provider and model pair. The dashboard keeps the last five successful timings and shows the latest failure separately.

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

Running `tlate` alone opens the offline demo. It uses synthetic timings and reads no credentials. **Real requests require `--live` and may incur charges.** Use `--list` to query the model catalog first.

```sh
tlate --list --provider groq
tlate --live --provider groq --limit 1 --once
tlate --live --model groq/MODEL_ID --model openrouter/ORG/MODEL_ID --json --no-cache
```

Replace the model IDs with names available to your account. The first slash separates provider from model. Exact selections skip discovery, including price and modality filters. This also works with providers that do not expose a catalog for your key.

| Option | Behavior |
| --- | --- |
| `--provider NAME` | Repeat to restrict discovery. The default uses all configured providers. |
| `--model NAME/ID` | Select up to 100 explicit models with `--live`. |
| `--limit N` | Probe at most N discovered models per provider, in alphabetical order. Defaults to 2. |
| `--workers N` | Concurrent requests, 1 to 15. Defaults to 4. |
| `--timeout SEC` | Socket timeout in seconds. Defaults to 12. |
| `--once` | One fresh round, including models on cooldown. Automatic with redirected output. |
| `--json` | One round, with `mode`, `results` and provider-level `errors`. |
| `--no-cache` | Skip disk history. Combine with `--once` to isolate one measurement. |

Exit 0 means the round succeeded, 1 indicates a provider or probe failure, and 2 indicates invalid input or a local error. Rows with errors stay in the output. The simulated timeout in demo mode does not fail the command.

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

Catalogs are best effort. Discovery uses the first result page and filters common non-chat models. OpenRouter discovery requires zero listed prompt and completion prices. Check billing and quotas with your provider.

## Dashboard

| Key | Action |
| --- | --- |
| Up / Down | Select a model |
| / | Filter by provider or model. Enter accepts and Esc clears. |
| Tab | Sort by median, model name, context or provider |
| F5 | Send a fresh probe for the selected model in live mode |
| Enter, then Y | Confirm a config update in live mode |
| Q / Esc | Exit when outside the filter |

OpenCode updates target the existing `~/.config/opencode/opencode.json` (honors `XDG_CONFIG_HOME`). Only the default `model` changes. For Oh My OpenCode, explicitly pass `--config ~/.opencode/oh-my-opencode.json`. In that mode the confirmation applies to **all** agents and categories in that file. The file must be valid JSON. A timestamped backup is saved beside it before atomic replacement. Restore the backup to undo. Verify that your OpenCode installation supports the selected provider and ID.

## What the numbers mean

A probe sends “Hi” with an output budget of one token and measures elapsed time through the complete non-streaming response, including connection setup and JSON decoding. This measures end-to-end latency for that request. It cannot tell you time to first token or sustained throughput. Some models reject a one-token budget.

History lives in `~/.cache/tetralatency/history-v2.json` or under `XDG_CACHE_HOME`. Older unqualified model histories are ignored because two providers may serve the same ID. The interactive sampler waits an hour between attempts per model, or 24 hours for Google and Cohere. A failed attempt updates status without entering the median.

## Test

```sh
python -m unittest discover -s tests
npm test
```

Tests use fixtures and temporary config files. No provider keys required.

[MIT](LICENSE)
