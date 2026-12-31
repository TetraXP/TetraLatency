import io
import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import tlate
import tlate_providers as api
import tlate_screen as screen


class ClientTests(unittest.TestCase):
    def test_all_protocols(self):
        for provider in api.BASES:
            def send(url, key, name, timeout, payload, provider=provider):
                self.assertEqual((key, name, timeout), ("fixture", provider, 5))
                self.assertNotIn("fixture", url)
                if provider == "google":
                    self.assertTrue(url.endswith("/models/test:generateContent"))
                    self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 1)
                    return {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}
                self.assertEqual(payload["model"], "test")
                self.assertEqual(payload["max_tokens"], 1)
                if provider == "cohere":
                    self.assertTrue(url.endswith("/v2/chat"))
                    return {"message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}}
                self.assertTrue(url.endswith("/chat/completions"))
                return {"choices": [{"message": {"content": "Hi"}, "finish_reason": "length"}]}
            with self.subTest(provider=provider):
                self.assertGreaterEqual(api.probe(provider, "test", "fixture", 5, send), 0)

    def test_malformed_completions_do_not_count_as_samples(self):
        for provider, body in [
            ("groq", {"choices": []}),
            ("groq", {"choices": "busy"}),
            ("groq", {"choices": [{"index": 0}]}),
            ("groq", {"choices": [{"message": {"content": ""}}]}),
            ("openrouter", {"choices": [{"error": {"code": 503}, "finish_reason": "error"}]}),
            ("openrouter", {"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}]}),
            ("google", {"candidates": [None]}),
            ("google", {"candidates": [{"finishReason": "SAFETY"}]}),
            ("google", {"candidates": [{"content": {"parts": [{}]}}]}),
            ("google", {"candidates": [{"content": {"parts": "bad"}}]}),
            ("cohere", {"message": {"role": "assistant", "content": []}}),
            ("cohere", {"message": "retry"}),
        ]:
            with self.subTest(provider=provider, body=body), self.assertRaisesRegex(api.ProviderError, "no completion"):
                api.probe(provider, "test", "fixture", 5, Mock(return_value=body))

    def test_failed_completion_keeps_previous_latency(self):
        row = tlate.Row("openrouter", "test")
        row.record(123, "ok")
        send = Mock(return_value={"choices": [{"error": {"code": 503}}]})
        sampler = tlate.Sampler({"openrouter": "k"}, tlate.parse_args([]), lambda *args: api.probe(*args, send))
        try:
            sampler.submit(row, force=True)
            sampler.collect(wait=True)
            self.assertEqual((row.status, row.samples, row.median), ("no completion", [123], 123))
        finally:
            sampler.close()

    def test_catalog_filters(self):
        google = {"models": [
            {"name": "models/test", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 123},
            {"name": "models/malformed", "supportedGenerationMethods": True},
            {"name": "models/string", "supportedGenerationMethods": "generateContent"},
            {"name": "models/", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models//bad", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/no-chat"}]}
        self.assertEqual(api.catalog("google", "k", 1, lambda *a: google), [("test", 123)])
        router = {"data": [
            {"id": "org/free:free", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "org/unknown"}, {"id": "org/paid", "pricing": {"prompt": "0", "completion": "1"}}]}
        self.assertEqual(api.catalog("openrouter", "k", 1, lambda *a: router), [("org/free:free", 0)])
        self.assertIs(api.valid_id("host\nbad"), False)
        self.assertFalse(api.valid_id("../bad"))

    def test_malformed_catalog(self):
        with self.assertRaises(api.ProviderError):
            api.catalog("groq", "k", 1, lambda *a: {"data": "bad"})

    def test_no_redirects(self):
        self.assertIsNone(api.NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.com"))

    def test_key_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "opencode/auth.json"
            path.parent.mkdir()
            path.write_text('{"google":{"key":"saved"}, "cohere":{"key":"old"}}')
            with patch.dict("os.environ", {"XDG_DATA_HOME": tmp, "COHERE_API_KEY": "new"}, clear=True):
                self.assertEqual(api.api_keys(), {"google": "saved", "cohere": "new"})

    def test_live_cli_with_injected_responses(self):
        args = ["--live", "--no-cache", "--json", "--model", "groq/same", "--model", "cerebras/same"]
        out = io.StringIO()
        def respond(p, m, k, t):
            if p == "groq":
                raise api.ProviderError("HTTP 429")
            return 512
        with patch.object(tlate, "api_keys", return_value={"groq": "secret", "cerebras": "secret"}), \
             patch.object(tlate, "probe", respond), redirect_stdout(out):
            self.assertEqual(tlate.main(args), 1)
        self.assertNotIn("secret", out.getvalue())
        r = json.loads(out.getvalue())["results"]
        self.assertEqual([(x["provider"], x["status"], x["median_ms"]) for x in r],
                         [("cerebras", "ok", 512), ("groq", "HTTP 429", None)])

    def test_invalid_arguments_fail_before_reading_keys(self):
        for args in (["--liv"], ["--live", "--model", "groq/"], ["--live", "--model", "unknown/test"]):
            with self.subTest(args=args), patch.object(tlate, "api_keys", side_effect=AssertionError):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_code:
                    tlate.main(args)
                self.assertEqual(exit_code.exception.code, 2)

    def test_repeated_exact_model_skips_catalog_and_probes_once(self):
        args = ["--live", "--no-cache", "--json"] + ["--model", "openrouter/org/model:free"] * 2
        with patch.object(tlate, "api_keys", return_value={"openrouter": "test"}), \
             patch.object(tlate, "catalog", side_effect=AssertionError), \
             patch.object(tlate, "probe", return_value=100) as probe, redirect_stdout(io.StringIO()):
            self.assertEqual(tlate.main(args), 0)
            probe.assert_called_once_with("openrouter", "org/model:free", "test", 12)

    def test_list_keeps_all_models_when_another_provider_lacks_a_key(self):
        args = ["--list", "--json", "--limit", "1", "--provider", "groq", "--provider", "google"]
        output = io.StringIO()
        with patch.object(tlate, "api_keys", return_value={"groq": "test"}), \
             patch.object(tlate, "catalog", return_value=[("a", 10), ("b", 20)]), \
             patch.object(tlate, "probe", side_effect=AssertionError) as probe, redirect_stdout(output):
            self.assertEqual(tlate.main(args), 1)
            probe.assert_not_called()
        result = json.loads(output.getvalue())
        self.assertEqual(result["errors"], {"google": "missing key"})
        self.assertEqual([row["model"] for row in result["results"]], ["a", "b"])

    def test_history_write_failure_keeps_the_completed_json_report(self):
        output = io.StringIO()
        with patch.object(tlate, "api_keys", return_value={"groq": "test"}), \
             patch.object(tlate, "probe", return_value=37), patch.object(tlate, "restore"), \
             patch.object(tlate, "save_cache", side_effect=PermissionError), redirect_stdout(output), \
             self.assertRaises(PermissionError):
            tlate.main(["--live", "--json", "--model", "groq/test"])
        self.assertEqual(json.loads(output.getvalue())["results"][0]["median_ms"], 37)

    def test_demo_does_not_read_keys(self):
        with patch.object(tlate, "api_keys", side_effect=AssertionError), redirect_stdout(io.StringIO()):
            self.assertEqual(tlate.main(["--demo", "--json"]), 0)


class DashboardTests(unittest.TestCase):
    def test_cache_identity_and_rolling_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            a, b = tlate.Row("groq", "shared"), tlate.Row("cerebras", "shared")
            for n in range(7):
                a.record(n, "ok")
            a.record(None, "timeout")
            b.record(200, "ok")
            tlate.save_cache([a], path)
            tlate.save_cache([b], path)
            a, b = tlate.Row("groq", "shared"), tlate.Row("cerebras", "shared")
            tlate.restore([a, b], path)
            self.assertEqual((a.samples, a.median, a.status), ([2, 3, 4, 5, 6], 4, "timeout"))
            self.assertEqual(b.median, 200)

    def test_nonfinite_history_does_not_block_other_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            path.write_text('{"groq/old":{"samples_ms":[NaN,1e400],"last_attempt":10},'
                            '"groq/good":{"samples_ms":[42],"last_attempt":10}}')
            new = tlate.Row("groq", "new")
            new.record(83, "ok")
            tlate.save_cache([new], path)
            rows = [tlate.Row("groq", name) for name in ("old", "good", "new")]
            tlate.restore(rows, path)
            self.assertEqual([row.samples for row in rows], [[], [42], [83]])

    def test_cooldown_and_duplicate_suppression(self):
        calls = []
        def send(*args):
            calls.append(1)
            return 100
        row = tlate.Row("groq", "model")
        s = tlate.Sampler({"groq": "dummy"}, tlate.parse_args([]), send)
        try:
            s.submit(row)
            s.submit(row, force=True)
            s.collect(wait=True)
            s.submit(row)
            self.assertEqual(len(calls), 1)
            s.submit(row, force=True)
            s.collect(wait=True)
            self.assertEqual(len(calls), 2)
        finally:
            s.close()

    def test_failed_replacement_preserves_original_and_removes_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            path.write_text("{}")
            with patch("os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                tlate.write_json(path, {"new": 1})
            self.assertEqual(path.read_text(), "{}")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_config_backup_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "opencode.json"
            original = b'{"theme":"test","provider":{"groq":{"other":3}}}'
            path.write_bytes(original)
            backup = tlate.set_model(tlate.Row("groq", "shared"), path)
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(json.loads(path.read_bytes()), {**json.loads(original), "model": "groq/shared"})

    def test_bad_config_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "opencode.json"
            path.write_text("not json")
            with self.assertRaises(ValueError):
                tlate.set_model(tlate.Row("groq", "model"), path)
            self.assertEqual(path.read_text(), "not json")

    def test_ambiguous_agent_config_is_rejected_before_creating_a_backup(self):
        for original in [
            '{"agents":{"dev":{"tools":true},"dev":{"model":"other"}}}',
            '{"agents":{"dev":{}},"categories":{"one":false}}',
        ]:
            with self.subTest(original=original), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "oh-my-opencode.json"
                path.write_text(original)
                with self.assertRaises(ValueError):
                    tlate.set_model(tlate.Row("groq", "test"), path)
                self.assertEqual(path.read_text(), original)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_agent_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oh-my-opencode.json"
            path.write_text('{"agents":{"dev":{"tools":true}},"categories":{"one":{}}}')
            tlate.set_model(tlate.Row("google", "gemini"), path)
            obj = json.loads(path.read_text())
            self.assertTrue(obj["agents"]["dev"]["tools"])
            self.assertEqual(obj["categories"]["one"]["model"], "google/gemini")

    @unittest.skipIf(os.name == "nt", "POSIX terminal input")
    def test_eof_stops_input_even_during_an_escape_sequence(self):
        for data in ([b""], [b"\x1b", b""]):
            with self.subTest(data=data), patch("select.select", return_value=([0], [], [])), \
                 patch("os.read", side_effect=data), patch.object(screen.sys, "stdin", Mock()):
                self.assertIsNone(screen.keypress())

    @unittest.skipIf(os.name == "nt", "POSIX terminal modes")
    def test_terminal_mode_restored_when_output_closes(self):
        with patch("termios.tcgetattr", return_value=[]), patch("tty.setcbreak"), \
             patch("termios.tcsetattr") as restore, patch.object(screen.sys, "stdin", Mock()), \
             patch("builtins.print", side_effect=[None, BrokenPipeError()]):
            with self.assertRaises(BrokenPipeError), screen.terminal():
                pass
            restore.assert_called_once()

    def test_tab_sorts_by_model_name_independently_of_provider(self):
        rows = [tlate.Row("groq", "a"), tlate.Row("cerebras", "z")]
        with patch.object(screen, "terminal", nullcontext), redirect_stdout(io.StringIO()), \
             patch.object(screen, "keypress", side_effect=["\t", "\t", "\t", None]), \
             patch.object(screen.shutil, "get_terminal_size", return_value=(100, 22)), \
             patch.object(screen, "render", wraps=screen.render) as render:
            self.assertEqual(screen.dashboard(rows, None, None, tlate.sort_key, None, None, {}), 0)
        orders = {call.args[4]: [r.model for r in call.args[0]] for call in render.call_args_list}
        self.assertEqual(orders["name"], ["a", "z"])
        self.assertEqual(orders["provider"], ["z", "a"])

    def run_dashboard(self, path, keys, size=(100, 22)):
        sampler = Mock(pending={})
        sampler.collect.return_value = False
        output = io.StringIO()
        row = tlate.Row("codestral", "test")
        def keypress():
            key = next(keys)
            if isinstance(key, tuple):
                terminal_size.return_value = key
                return ""
            return key
        with patch.object(screen, "terminal", nullcontext), patch.object(screen, "keypress", keypress), \
             patch.object(screen.shutil, "get_terminal_size", return_value=size) as terminal_size, redirect_stdout(output):
            screen.dashboard([row], sampler, path, tlate.sort_key, tlate.set_model, None, {})
        return output.getvalue()

    def test_confirmation_names_the_model_written_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "opencode.json"
            path.write_text("{}")
            output = self.run_dashboard(path, iter(["\r", "y", "q"]))
            self.assertIn("Y/N set OpenCode default to mistral/test?", output)
            self.assertEqual(json.loads(path.read_text()), {"model": "mistral/test"})

    def test_hidden_truncated_or_resized_confirmation_cannot_write(self):
        for size, keys in [
            ((36, 8), ["\r", "y"]),
            ((44, 9), ["\r", "y"]),
            ((100, 22), ["\r", "", (36, 8), (100, 22), "y"]),
        ]:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "oh-my-opencode.json"
                original = '{"agents":{"dev":{}},"categories":{"one":{}}}'
                path.write_text(original)
                self.run_dashboard(path, iter([*keys, screen.ESC, "q"]), size)
                self.assertEqual(path.read_text(), original)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_terminal_viewports(self):
        for width, height in [(36, 8), (55, 10), (110, 22)]:
            view, _ = screen.render(tlate.demo_rows(), 0, width, height, "provider", "", "DEMO", "", {})
            self.assertLessEqual(len(view), height)
            self.assertTrue(view)


if __name__ == "__main__":
    unittest.main()
