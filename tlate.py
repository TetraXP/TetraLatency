#!/usr/bin/env python3
"""TetraLatency command line and sampling loop."""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path

from tlate_providers import BASES, ProviderError, api_keys, catalog, probe, valid_id

VERSION = "1.1.0"
HISTORY_SIZE = 5
CACHE = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "tetralatency/history-v2.json"
CONFIG = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "opencode/opencode.json"
DEMO = [
    ("groq", "example-small", 32768, 138),
    ("cerebras", "example-small", 32768, 221),
    ("openrouter", "example/medium:free", 65536, 513),
    ("google", "example-large", 131072, 926),
    ("mistral", "example-code", 32768, 317),
    ("cohere", "example-chat", 16384, None),
]


@dataclass
class Row:
    provider: str
    model: str
    context: int = 0
    samples: list = field(default_factory=list)
    status: str = "pending"
    last: float = 0

    @property
    def name(self):
        return f"{self.provider}/{self.model}"

    @property
    def config_id(self):
        return f"mistral/{self.model}" if self.provider == "codestral" else self.name

    @property
    def median(self):
        return round(statistics.median(self.samples), 2) if self.samples else None

    def record(self, ms, status):
        self.status = status
        self.last = time.time()
        if ms is not None:
            self.samples = (self.samples + [ms])[-HISTORY_SIZE:]

    def result(self):
        return dict(provider=self.provider, model=self.model, context=self.context or None,
                    status=self.status, median_ms=self.median, samples_ms=self.samples,
                    last_attempt=self.last or None)


def demo_rows():
    rows = []
    for provider, name, context, ms in DEMO:
        row = Row(provider, name, context)
        row.samples = [ms + i for i in (-12, 6, -3, 4, 0)] if ms else []
        row.status = "ok" if ms else "timeout"
        rows.append(row)
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    try:
        with tmp:
            json.dump(data, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def read_cache(path):
    def finite_number(text):
        value = float(text)
        return value if math.isfinite(value) else None

    try:
        # A malformed sample in an unrelated row must not break the next strict JSON write.
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=finite_number, parse_constant=finite_number)
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def restore(rows, path):
    saved = read_cache(path)
    for row in rows:
        data = saved.get(row.name)
        if not isinstance(data, dict):
            continue
        values = data.get("samples_ms")
        last = data.get("last_attempt")
        if (isinstance(values, list) and all(type(x) in (int, float) and 0 <= x <= 3600000 for x in values)
                and type(last) in (float, int) and 0 < last <= time.time()):
            row.samples = values[-HISTORY_SIZE:]
            row.last = last
            status = data.get("status", "pending")
            row.status = status if isinstance(status, str) and status.isprintable() and len(status) < 40 else "pending"


def save_cache(rows, path):
    data = read_cache(path)
    data.update({r.name: r.result() for r in rows if r.last})
    write_json(path, data)


def config_object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate key in config")
    return fields


def set_model(row, path):
    if path.is_symlink():
        raise ValueError("refusing to replace a symlink")
    original = path.read_bytes()
    data = json.loads(original, object_pairs_hook=config_object)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    name = row.config_id
    if path.stem == "oh-my-opencode":
        groups = [data.get(k, {}) for k in ("agents", "categories")]
        if not all(isinstance(g, dict) for g in groups):
            raise ValueError("invalid agent groups")
        entries = [entry for group in groups for entry in group.values()]
        if not all(isinstance(entry, dict) for entry in entries):
            raise ValueError("each agent and category must be a JSON object")
        if not entries:
            raise ValueError("no agents or categories configured")
        for entry in entries:
            entry["model"] = name
    else:
        data["model"] = name
    backup = path.with_name(f"{path.name}.{time.time_ns()}.bak")
    with open(backup, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(original)
    if path.read_bytes() != original:
        raise ValueError("config changed during update")
    write_json(path, data)
    return backup


def model_spec(value):
    provider, _, model = value.partition("/")
    if provider not in BASES or not valid_id(model):
        raise argparse.ArgumentTypeError("expected PROVIDER/ID with a supported provider and a valid model ID")
    return provider, model


def discover(args, keys):
    rows, failures = [], {}
    if args.model:
        for provider, model in dict.fromkeys(args.model):
            if provider not in keys:
                raise ValueError(f"no key for {provider}")
            rows.append(Row(provider, model))
        return rows, failures

    providers = list(dict.fromkeys(args.provider or keys))
    if not providers:
        raise ValueError("no provider keys found. Try --demo or export a provider API key.")
    limit = None if args.list else args.limit
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {p: pool.submit(catalog, p, keys[p], args.timeout) for p in providers if p in keys}
        for provider in providers:
            if provider not in pending:
                failures[provider] = "missing key"
                continue
            try:
                models = pending[provider].result()
            except ProviderError as exc:
                failures[provider] = str(exc)
                continue
            if not models:
                failures[provider] = "no matching models"
            rows.extend(Row(provider, name, context) for name, context in models[:limit])
    return rows, failures


class Sampler:
    def __init__(self, keys, args, call=None):
        self.pool = futures.ThreadPoolExecutor(max_workers=args.workers)
        self.pending = {}
        self.keys, self.args, self.call = keys, args, call or probe

    def submit(self, row, force=False):
        cooldown = 86400 if row.provider in ("google", "cohere") else 3600
        if row.name in self.pending or (not force and time.time() - row.last < cooldown):
            return
        future = self.pool.submit(self.call, row.provider, row.model, self.keys[row.provider], self.args.timeout)
        self.pending[row.name] = (row, future)

    def collect(self, wait=False):
        updated = False
        for name, (row, future) in list(self.pending.items()):
            if not wait and not future.done():
                continue
            try:
                row.record(future.result(), "ok")
            except ProviderError as exc:
                row.record(None, str(exc))
            except Exception:
                row.record(None, "request failed")
            del self.pending[name]
            updated = True
        return updated

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def sort_key(row):
    return row.status != "ok", row.median if row.samples else math.inf, row.name


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare model API response times. Offline demo by default.",
                                     allow_abbrev=False)
    parser.add_argument("--version", action="version", version="TetraLatency " + VERSION)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="synthetic results, no network or credentials")
    mode.add_argument("--live", action="store_true", help="send real, potentially billable probes")
    mode.add_argument("--list", action="store_true", help="discover models without sending chat requests")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--provider", action="append", choices=sorted(BASES), help="repeat to select providers")
    target.add_argument("--model", action="append", type=model_spec, metavar="PROVIDER/ID",
                        help="probe an exact model with --live, repeatable")
    parser.add_argument("--limit", type=int, default=2, help="maximum discovered models per provider (default 2)")
    parser.add_argument("--workers", type=int, default=4, help="concurrent requests, 1 to 15")
    parser.add_argument("--timeout", type=float, default=12, help="network timeout in seconds")
    parser.add_argument("--once", action="store_true", help="fresh single round, then exit")
    parser.add_argument("--json", action="store_true", help="one round as JSON")
    parser.add_argument("--no-cache", action="store_true", help="skip history reads and writes")
    parser.add_argument("--config", type=Path, default=CONFIG, help="existing OpenCode JSON file for confirmed changes")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 15:
        parser.error("--workers must be between 1 and 15")
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    if not 0 < args.timeout <= 120:
        parser.error("--timeout must be greater than 0 and at most 120 seconds")
    if args.model and not args.live:
        parser.error("--model requires --live")
    if args.model and len(args.model) > 100:
        parser.error("--model accepts at most 100 entries")
    if args.provider and not (args.live or args.list):
        parser.error("--provider requires --live or --list")
    return args


def main(argv=None):
    args = parse_args(argv)
    demo = not (args.live or args.list)
    keys = {} if demo else api_keys()
    rows, failures = (demo_rows(), {}) if demo else discover(args, keys)
    interactive = bool(rows) and not (args.once or args.json or args.list) and sys.stdin.isatty() and sys.stdout.isatty()
    sampler = Sampler(keys, args) if args.live and rows else None
    cache = None if args.no_cache or not sampler else CACHE
    if cache:
        restore(rows, cache)
    try:
        if not args.json:
            for provider, issue in failures.items():
                print(f"{provider}: {issue}", file=sys.stderr)
        if interactive:
            from tlate_screen import dashboard
            return dashboard(rows, sampler, args.config, sort_key, set_model,
                             lambda: save_cache(rows, cache) if cache else None, failures)
        if sampler:
            for row in rows:
                sampler.submit(row, force=True)
            sampler.collect(wait=True)
        if args.list:
            for row in rows:
                row.status = "available"
        rows.sort(key=sort_key)
        if args.json:
            print(json.dumps(dict(mode="demo" if demo else ("list" if args.list else "live"),
                                  results=[r.result() for r in rows], errors=failures), allow_nan=False))
        else:
            if demo:
                print("DEMO  Synthetic measurements. Use --live for real requests.")
            for r in rows:
                ms = f"{r.median:.1f} ms" if r.samples else "-"
                print(f"{r.name:48} {ms:>12}  {r.status}")
        # Keep completed measurements available even if saving local history fails.
        if cache:
            save_cache(rows, cache)
        return int(bool(failures) or not rows or (args.live and any(r.status != "ok" for r in rows)))
    finally:
        if sampler:
            sampler.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError) as exc:
        print(f"tlate: {exc}", file=sys.stderr)
        sys.exit(2)
