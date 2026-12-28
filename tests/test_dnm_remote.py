"""DNM v2 Remote Full-Forward: speculative exato sobre socket real."""
import math
import random
import unittest

from hpsi.memory.dnm_remote import (
    DnmRemoteError,
    RemoteForwardClient,
    RemoteForwardServer,
    acceptance_alpha,
    gumbel_sample,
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
                                  burst_k=8, seed=42)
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
                    client.generate(self.draft, [1], max_tokens=4, seed=1)
        finally:
            server.stop()

    def test_deterministic_same_seed_same_output(self):
        outs = []
        for _ in range(2):
            with RemoteForwardClient("127.0.0.1",
                                     self.server.port) as client:
                outs.append(client.generate(self.draft, [5, 6],
                                            max_tokens=24, burst_k=4,
                                            seed=99))
        self.assertEqual(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()
