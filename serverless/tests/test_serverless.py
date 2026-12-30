import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hpsi_serverless import Config, chat, redact, redact_payload

class T(unittest.TestCase):
    def test_env_parsing(self):
        c = Config.from_env({"HPSI_SERVERLESS_ENDPOINT": "https://x.modal.run",
                             "HPSI_MODEL": "qwen3-8b", "HPSI_IDLE_TIMEOUT_S": "30",
                             "HPSI_SERVERLESS_API_KEY": "SECRETKEYXYZ"})
        self.assertEqual((c.idle_timeout_s, c.model), (30, "qwen3-8b"))
        self.assertNotIn("SECRETKEYXYZ", repr(c))  # key never in repr/logs

    def test_closed_refused(self):
        for ep, model in [("https://api.openai.com", "gpt-4"),
                          ("https://x.runpod.ai", "claude-3")]:
            with self.assertRaises(ValueError):
                Config(endpoint=ep, model=model).validate()

    def test_redaction_before_forward(self):
        seen = {}
        def mock(url, payload, key, timeout):
            seen.update(payload); return {"ok": True}
        cfg = Config(endpoint="https://x.modal.run", model="qwen", api_key="k")
        out = chat(cfg, [{"role": "user",
                          "content": "key sk-abcdefgh12345678 password: hunter2"}],
                   transport=mock, sleep=lambda s: None)
        blob = str(seen)
        self.assertNotIn("sk-abcdefgh", blob); self.assertNotIn("hunter2", blob)
        self.assertEqual(out["metrics"]["dense_bytes_materialized"], 0)

    def test_cold_start_retry_mock(self):
        calls = {"n": 0}
        def flaky(url, payload, key, timeout):
            calls["n"] += 1
            if calls["n"] < 3: raise TimeoutError("cold start")
            return {"ok": True}
        cfg = Config(endpoint="https://x.runpod.ai", model="llama",
                     max_retries=5, retry_backoff_s=0)
        out = chat(cfg, [{"role": "user", "content": "hi"}],
                   transport=flaky, sleep=lambda s: None)
        self.assertEqual(out["attempts"], 3)

    def test_cold_start_exhausted(self):
        def dead(url, payload, key, timeout): raise TimeoutError()
        cfg = Config(endpoint="https://x.modal.run", model="mistral",
                     max_retries=2, retry_backoff_s=0)
        with self.assertRaises(RuntimeError):
            chat(cfg, [], transport=dead, sleep=lambda s: None)

    def test_no_endpoint_no_external_call(self):
        with self.assertRaises(ValueError):
            chat(Config(model="qwen"), [], transport=lambda *a: 1/0)

if __name__ == "__main__":
    unittest.main()
