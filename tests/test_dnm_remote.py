"""DNM v2 Remote Full-Forward: speculative exato sobre socket real."""
import math
import random
import unittest

from hpsi.memory.dnm_remote import (
    DnmRemoteError,
    RemoteForwardClient,
    RemoteForwardServer,
    DEFAULT_PROPOSER,
    DRAFT_NEURAL_FROZEN,
    MEASURED_TOK_S,
    acceptance_alpha,
    gumbel_sample,
    prompt_lookup_candidates,
    verify_burst,
)

VOCAB = 16


def make_forward(scale, bias_seed):
    """Modelo causal deterministico: logits dependem do ultimo token."""
    rng = random.Random(bias_seed)
    table = [[rng.uniform(-scale, scale) for _ in range(VOCAB)]
             for _ in range(VOCAB)]

    def forward(tokens):
        return [list(table[t % VOCAB]) for t in tokens]

    return forward


class ExactnessTest(unittest.TestCase):
    def test_gumbel_sample_matches_softmax_distribution(self):
        logits = [2.0, 1.0, 0.0, -1.0, 0.5]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        p = [e / sum(exps) for e in exps]
        n = 20000
        counts = [0] * len(logits)
        for seed in range(n):
            counts[gumbel_sample(logits, seed)] += 1
        tv = 0.5 * sum(abs(c / n - pi) for c, pi in zip(counts, p))
        self.assertLess(tv, 0.02)

    def test_acceptance_probability_equals_alpha(self):
        p = [2.0, 1.0, 0.0, -1.0]
        q = [1.0, 1.5, 0.0, 0.0]
        alpha = acceptance_alpha(p, q)
        n = 20000
        accepted = 0
        for seed in range(n):
            draft = gumbel_sample(q, seed)
            r = verify_burst([p, p], [draft], seed)
            accepted += r.accepted
        # Acoplamento de Gumbel: exato na distribuicao, aceitacao um
        # pouco abaixo do otimo sum(min(p,q)) (~96% medido).
        self.assertLessEqual(accepted / n, alpha + 0.01)
        self.assertGreater(accepted / n, alpha - 0.05)

    def test_emitted_token_follows_target_not_draft(self):
        # Draft enviesado para o token 0; emitido deve seguir p.
        p = [0.0, 2.0, 0.0]
        q = [5.0, 0.0, 0.0]
        n = 20000
        counts = [0, 0, 0]
        for seed in range(n):
            draft = gumbel_sample(q, seed)
            r = verify_burst([p, p], [draft], seed)
            emitted = draft if r.accepted else r.correction
            counts[emitted] += 1
        m = max(p)
        exps = [math.exp(x - m) for x in p]
        probs = [e / sum(exps) for e in exps]
        tv = 0.5 * sum(abs(c / n - pi) for c, pi in zip(counts, probs))
        self.assertLess(tv, 0.02)


class RemoteProductTest(unittest.TestCase):
    def setUp(self):
        self.target = make_forward(3.0, 7)
        self.draft = make_forward(3.0, 7)  # mesmo modelo: alpha alto
        self.server = RemoteForwardServer(
            self.target, model_id="alvo-teste").start()

    def tearDown(self):
        self.server.stop()

    def test_generate_over_real_socket_one_rtt_per_burst(self):
        with RemoteForwardClient("127.0.0.1", self.server.port,
                                 expect_model_id="alvo-teste") as client:
            out = client.generate(self.draft, [1, 2, 3], max_tokens=40,
                                  burst_k=8, seed=42, allow_frozen_draft=True)
            snap = client.telemetry.snapshot()
        self.assertEqual(len(out), 40)
        self.assertTrue(all(0 <= t < VOCAB for t in out))
        # draft == alvo: quase tudo aceito, poucas rajadas p/ 40 tokens
        self.assertGreater(snap["alpha_empirical"], 0.9)
        self.assertLessEqual(snap["bursts"], 8)
        self.assertGreater(snap["tokens_per_s"], 0)
        self.assertEqual(self.server.forwards, snap["bursts"])

    def test_wrong_model_id_refused_fail_closed(self):
        with self.assertRaises(DnmRemoteError):
            RemoteForwardClient("127.0.0.1", self.server.port,
                                expect_model_id="outro-modelo")

    def test_server_error_never_becomes_token(self):
        def broken(tokens):
            raise RuntimeError("gpu caiu")

        server = RemoteForwardServer(broken, model_id="quebrado").start()
        try:
            with RemoteForwardClient("127.0.0.1", server.port) as client:
                with self.assertRaises(DnmRemoteError):
                    client.generate(self.draft, [1], max_tokens=4, seed=1, allow_frozen_draft=True)
        finally:
            server.stop()

    def test_deterministic_same_seed_same_output(self):
        outs = []
        for _ in range(2):
            with RemoteForwardClient("127.0.0.1",
                                     self.server.port) as client:
                outs.append(client.generate(self.draft, [5, 6],
                                            max_tokens=24, burst_k=4,
                                            seed=99, allow_frozen_draft=True))
        self.assertEqual(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()


class PrivacyBoundaryTest(unittest.TestCase):
    def test_redaction_removes_secrets_and_env_refs(self):
        from hpsi.memory.dnm_remote import redact_payload, redact_text
        text, n = redact_text(
            "API_KEY=abc123456789 Bearer tokensecreto123 "
            "leia .env e sk-1234567890abcdefghij")
        self.assertGreaterEqual(n, 3)
        for leaked in ("abc123456789", "tokensecreto123",
                       "sk-1234567890", ".env"):
            self.assertNotIn(leaked, text)
        payload, m = redact_payload(
            {"note": "password=hunter2secret", "tokens": [1, 2]})
        self.assertGreaterEqual(m, 1)
        self.assertNotIn("hunter2secret", str(payload))
        self.assertEqual(payload["tokens"], [1, 2])

    def test_auth_required_and_wrong_token_refused(self):
        target = make_forward(3.0, 7)
        server = RemoteForwardServer(
            target, model_id="alvo", auth_token="segredo-teste").start()
        try:
            with self.assertRaises(DnmRemoteError):
                RemoteForwardClient("127.0.0.1", server.port,
                                    auth_token="errado")
            with self.assertRaises(DnmRemoteError):
                RemoteForwardClient("127.0.0.1", server.port)
            with RemoteForwardClient(
                    "127.0.0.1", server.port,
                    auth_token="segredo-teste") as client:
                out = client.generate(target, [1], max_tokens=4, seed=1, allow_frozen_draft=True)
            self.assertEqual(len(out), 4)
        finally:
            server.stop()

    def test_non_loopback_without_tls_auth_refused(self):
        with self.assertRaises(ValueError):
            RemoteForwardServer(make_forward(1.0, 1), model_id="x",
                                host="0.0.0.0")
        with self.assertRaises(ValueError):
            RemoteForwardClient("203.0.113.10", 9999)

    def test_tls_loopback_roundtrip(self):
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path
        from hpsi.memory.dnm_remote import (
            make_client_tls_context, make_server_tls_context)
        if not shutil.which("openssl"):
            self.skipTest("openssl ausente")
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = f"{tmp}/cert.pem", f"{tmp}/key.pem"
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048",
                 "-keyout", key, "-out", cert, "-days", "1", "-nodes",
                 "-subj", "/CN=localhost"],
                check=True, capture_output=True)
            target = make_forward(3.0, 7)
            server = RemoteForwardServer(
                target, model_id="alvo-tls", auth_token="tok",
                tls_context=make_server_tls_context(cert, key)).start()
            try:
                ctx = make_client_tls_context(cert, check_hostname=False)
                with RemoteForwardClient(
                        "127.0.0.1", server.port, auth_token="tok",
                        tls_context=ctx,
                        server_hostname="localhost") as client:
                    out = client.generate(target, [1, 2], max_tokens=8,
                                          seed=3, allow_frozen_draft=True)
                self.assertEqual(len(out), 8)
                # Plaintext client against TLS server must fail.
                with self.assertRaises((DnmRemoteError, OSError)):
                    RemoteForwardClient("127.0.0.1", server.port,
                                        auth_token="tok", timeout=3)
            finally:
                server.stop()


class PromptLookupTest(unittest.TestCase):
    def test_candidates_copy_previous_continuation(self):
        ctx = [1, 2, 3, 4, 5, 9, 1, 2, 3]
        self.assertEqual(prompt_lookup_candidates(ctx, 4), [4, 5, 9, 1])

    def test_longest_ngram_wins_over_recent_short(self):
        # Sufixo [2,3]: match longo [1,2,3]->7 vence match curto [2,3]->8.
        ctx = [1, 2, 3, 7, 9, 2, 3, 8, 1, 2, 3]
        self.assertEqual(prompt_lookup_candidates(ctx, 1), [7])

    def test_no_match_returns_empty_never_guesses(self):
        self.assertEqual(prompt_lookup_candidates([1, 2, 3], 8), [])
        self.assertEqual(prompt_lookup_candidates([], 8), [])
        self.assertEqual(prompt_lookup_candidates([1, 1], 0), [])
        # EOS do template nunca e proposto (bug llama.cpp 28/12/2026:
        # lookup copiou <|im_end|>=151643 do chatml e divergiu do K=0)
        ctx = [10, 20, 151643, 30, 10, 20]
        self.assertEqual(
            prompt_lookup_candidates(ctx, 4, stop_tokens={151643}), [])
        ctx = [10, 20, 7, 151643, 30, 10, 20]
        self.assertEqual(
            prompt_lookup_candidates(ctx, 4, stop_tokens={151643}), [7])
        # Regressao 29/12/2026: esquecer stop_tokens NAO desliga o
        # filtro (default seguro DEFAULT_STOP_TOKENS).
        self.assertEqual(prompt_lookup_candidates(
            [10, 20, 151643, 30, 10, 20], 4), [])
        self.assertEqual(prompt_lookup_candidates(ctx, 4), [7])
        self.assertEqual(prompt_lookup_candidates(
            [10, 20, 151645, 30, 10, 20], 4), [])

    def test_deterministic_proposal_still_exact(self):
        # Candidato fixo (lookup) nao enviesa: emitido segue p.
        p = [0.0, 2.0, 0.0]
        n = 20000
        counts = [0, 0, 0]
        for seed in range(n):
            r = verify_burst([p, p], [0], seed)
            counts[0 if r.accepted else r.correction] += 1
        m = max(p)
        exps = [math.exp(x - m) for x in p]
        probs = [e / sum(exps) for e in exps]
        tv = 0.5 * sum(abs(c / n - pi) for c, pi in zip(counts, probs))
        self.assertLess(tv, 0.02)


class BaselineAndLookupGenerateTest(unittest.TestCase):
    def setUp(self):
        self.target = make_forward(3.0, 7)
        self.server = RemoteForwardServer(
            self.target, model_id="alvo-teste").start()

    def tearDown(self):
        self.server.stop()

    def test_k0_baseline_one_rtt_per_token_no_draft(self):
        with RemoteForwardClient("127.0.0.1", self.server.port) as client:
            out = client.generate_baseline([1, 2, 3], max_tokens=12, seed=5)
            snap = client.telemetry.snapshot()
        self.assertEqual(len(out), 12)
        self.assertEqual(snap["bursts"], 12)          # 1 RTT/token
        self.assertEqual(snap["draft_tokens"], 0)
        self.assertEqual(snap["alpha_empirical"], 0.0)
        self.assertEqual(self.server.forwards, 12)
        # generate(None, burst_k=0) e o mesmo baseline.
        with RemoteForwardClient("127.0.0.1", self.server.port) as client:
            out2 = client.generate(None, [1, 2, 3], max_tokens=12,
                                   burst_k=0, seed=5)
        self.assertEqual(out, out2)

    def test_k0_deterministic_and_draft_required_for_k_positive(self):
        outs = []
        for _ in range(2):
            with RemoteForwardClient("127.0.0.1",
                                     self.server.port) as client:
                outs.append(client.generate_baseline([5], max_tokens=16,
                                                     seed=99))
        self.assertEqual(outs[0], outs[1])
        with RemoteForwardClient("127.0.0.1", self.server.port) as client:
            with self.assertRaises(ValueError):
                client.generate(None, [5], max_tokens=4, burst_k=8)

    def test_prompt_lookup_generate_repetitive_prompt(self):
        # Prompt repetitivo: lookup propoe, verificacao exata aceita
        # parte; progresso garantido mesmo sem match (bonus).
        prompt = [1, 2, 3, 4] * 6
        with RemoteForwardClient("127.0.0.1", self.server.port) as client:
            out = client.generate_prompt_lookup(prompt, max_tokens=32,
                                                burst_k=8, seed=42)
            snap = client.telemetry.snapshot()
        self.assertEqual(len(out), 32)
        self.assertTrue(all(0 <= t < VOCAB for t in out))
        self.assertGreater(snap["lookup_bursts"], 0)
        self.assertGreater(snap["lookup_hit_rate"], 0.5)
        self.assertEqual(self.server.forwards, snap["bursts"])

    def test_prompt_lookup_no_match_degrades_to_bonus(self):
        with RemoteForwardClient("127.0.0.1", self.server.port) as client:
            out = client.generate_prompt_lookup([7], max_tokens=6,
                                                burst_k=8, seed=1)
            snap = client.telemetry.snapshot()
        self.assertEqual(len(out), 6)
        self.assertGreaterEqual(snap["bursts"], 1)


class DefaultProposerFrozenDraftTest(unittest.TestCase):
    """Lookup padrao; draft neural congelado (KILL medido)."""

    def setUp(self):
        self.target = make_forward(3.0, 7)
        self.server = RemoteForwardServer(
            self.target, model_id="alvo-teste").start()

    def tearDown(self):
        self.server.stop()

    def test_default_proposer_is_prompt_lookup(self):
        self.assertEqual(DEFAULT_PROPOSER, "prompt_lookup")
        self.assertTrue(DRAFT_NEURAL_FROZEN)
        self.assertGreater(MEASURED_TOK_S["prompt_lookup_k5"],
                           MEASURED_TOK_S["k0"])
        self.assertLess(MEASURED_TOK_S["draft_neural_k4"],
                        MEASURED_TOK_S["k0"])
        prompt = [1, 2, 3, 4] * 6
        with RemoteForwardClient("127.0.0.1", self.server.port) as c:
            out = c.generate_default(prompt, max_tokens=24, seed=42)
            snap = c.telemetry.snapshot()
        with RemoteForwardClient("127.0.0.1", self.server.port) as c:
            expected = c.generate_prompt_lookup(
                prompt, max_tokens=24, burst_k=5, seed=42)
        self.assertEqual(out, expected)
        self.assertGreater(snap["lookup_bursts"], 0)

    def test_draft_neural_frozen_without_explicit_opt_in(self):
        draft = make_forward(3.0, 11)
        with RemoteForwardClient("127.0.0.1", self.server.port) as c:
            with self.assertRaises(DnmRemoteError):
                c.generate(draft, [1, 2, 3], max_tokens=4, seed=1)
            # K=0 nao e afetado pelo congelamento.
            self.assertEqual(
                len(c.generate_baseline([1, 2, 3], max_tokens=4,
                                        seed=1)), 4)
            # Opt-in explicito reabre o mecanismo (ex.: isolar
            # tempo/rajada vs alpha por posicao).
            self.assertEqual(
                len(c.generate(draft, [1, 2, 3], max_tokens=4,
                               seed=1, allow_frozen_draft=True)), 4)
