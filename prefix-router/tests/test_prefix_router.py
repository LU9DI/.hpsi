import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prefix_router import (PrefixCache, Segment, deps_for_files,
                           file_segment, slice_deps_for_segments,
                           route, SMALL_LOCAL, HEAVY)

B = 512  # block chars


def pad(s, n):
    return (s * (n // len(s) + 1))[:n]


class TestPrefixCache(unittest.TestCase):
    def test_cold_then_full_hit(self):
        c = PrefixCache()
        p = pad("abcdefgh", 3 * B + 100)
        self.assertEqual(c.lookup(p).hit_blocks, 0)
        c.insert(p)
        r = c.lookup(p)
        self.assertEqual(r.hit_blocks, 3)          # partial tail not cached
        self.assertEqual(r.hit_chars, 3 * B)

    def test_shared_prefix_partial_hit(self):
        c = PrefixCache()
        base = pad("A", 2 * B)
        c.insert(base + pad("B", 2 * B))
        r = c.lookup(base + pad("C", 2 * B))
        self.assertEqual(r.hit_blocks, 2)          # stops at divergence

    def test_divergence_in_first_block_zero_hit(self):
        c = PrefixCache()
        c.insert(pad("A", 4 * B))
        self.assertEqual(c.lookup(pad("Z", 4 * B)).hit_blocks, 0)

    def test_chain_order_matters(self):
        # Same blocks, different order: second block must not hit,
        # because its chained hash depends on the preceding block.
        c = PrefixCache()
        x, y = pad("x", B), pad("y", B)
        c.insert(x + y)
        self.assertEqual(c.lookup(y + x).hit_blocks, 0)

    def test_namespace_isolates(self):
        p = pad("A", 2 * B)
        c1, c2 = PrefixCache("m1"), PrefixCache("m2")
        c1.insert(p)
        self.assertEqual(c1.lookup(p).hit_blocks, 2)
        self.assertEqual(c2.lookup(p).hit_blocks, 0)

    def test_short_prompt_no_blocks(self):
        c = PrefixCache()
        c.insert("curto")
        self.assertEqual(c.lookup("curto").hit_blocks, 0)
        self.assertEqual(len(c), 0)

    def test_lru_eviction_bounds_size(self):
        c = PrefixCache(max_blocks=3)
        c.insert(pad("A", 2 * B))
        c.insert(pad("B", 2 * B))
        self.assertLessEqual(len(c), 3)

    def test_file_edit_invalidates_no_stale_hit(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            with open(path, "w") as fh:
                fh.write(pad("conteudo original. ", 3 * B))
            with open(path) as fh:
                prompt = fh.read()
            c = PrefixCache()
            c.insert(prompt, file_deps=deps_for_files([path]))
            self.assertEqual(c.lookup(prompt).hit_blocks, 3)
            # Edit the file; caller still holds the OLD prompt text.
            with open(path, "w") as fh:
                fh.write(pad("conteudo EDITADO! ", 3 * B))
            r = c.lookup(prompt)
            self.assertEqual(r.hit_blocks, 0)      # zero stale hits
            self.assertEqual(r.stale_evicted, 1)

    def test_deleted_file_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            with open(path, "w") as fh:
                fh.write(pad("x", 2 * B))
            c = PrefixCache()
            c.insert(pad("x", 2 * B), file_deps=deps_for_files([path]))
            os.remove(path)
            self.assertEqual(c.lookup(pad("x", 2 * B)).hit_blocks, 0)

    def test_invalidate_changed_files_sweep(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.md")
            with open(path, "w") as fh:
                fh.write("v1")
            c = PrefixCache()
            c.insert(pad("A", 2 * B), file_deps=deps_for_files([path]))
            c.insert(pad("B", 2 * B))  # no deps: must survive
            with open(path, "w") as fh:
                fh.write("v2")
            self.assertEqual(c.invalidate_changed_files(), 2)
            self.assertEqual(c.lookup(pad("B", 2 * B)).hit_blocks, 2)

    def test_unchanged_file_keeps_hitting(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.md")
            with open(path, "w") as fh:
                fh.write("estavel")
            c = PrefixCache()
            p = pad("A", 2 * B)
            c.insert(p, file_deps=deps_for_files([path]))
            for _ in range(3):
                self.assertEqual(c.lookup(p).hit_blocks, 2)


class TestPerBlockSliceDeps(unittest.TestCase):
    """Dependency per block: editing the end must keep the intact
    prefix hittable and serve zero stale blocks."""

    def _write(self, path, text):
        with open(path, "w") as fh:
            fh.write(text)

    def test_edit_at_end_keeps_intact_prefix_zero_stale(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", B) + pad("b", B) + pad("c", B) + pad("d", B)
            self._write(path, old)
            c = PrefixCache()
            c.insert_segments([file_segment(path)])
            self.assertEqual(c.lookup(old).hit_blocks, 4)
            new = old[:3 * B] + pad("D", B)  # edit only the last block
            self._write(path, new)
            r = c.lookup(old)                # caller holds OLD prompt
            self.assertEqual(r.hit_blocks, 3)   # intact prefix only...
            self.assertEqual(r.stale_evicted, 1)  # ...changed block never
            # Rebuilt prompt reuses the intact prefix (was 0 with
            # whole-file deps); the changed block does not hit.
            self.assertEqual(c.lookup(new).hit_blocks, 3)
            c.insert_segments([file_segment(path)])
            self.assertEqual(c.lookup(new).hit_blocks, 4)

    def test_append_keeps_all_old_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", B) + pad("b", B) + pad("c", B)
            self._write(path, old)
            c = PrefixCache()
            c.insert_segments([file_segment(path)])
            new = old + pad("z", B)
            self._write(path, new)           # append at the end
            r = c.lookup(old)
            self.assertEqual(r.hit_blocks, 3)
            self.assertEqual(r.stale_evicted, 0)
            self.assertEqual(c.lookup(new).hit_blocks, 3)

    def test_edit_at_beginning_zero_hit(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", B) + pad("b", B) + pad("c", B)
            self._write(path, old)
            c = PrefixCache()
            c.insert_segments([file_segment(path)])
            new = pad("A", B) + old[B:]
            self._write(path, new)
            r = c.lookup(old)
            self.assertEqual(r.hit_blocks, 0)
            self.assertEqual(r.stale_evicted, 1)
            self.assertEqual(c.lookup(new).hit_blocks, 0)

    def test_edit_middle_stops_before_changed_block(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", B) + pad("b", B) + pad("c", B) + pad("d", B)
            self._write(path, old)
            c = PrefixCache()
            c.insert_segments([file_segment(path)])
            new = old[:B] + pad("B", B) + old[2 * B:]
            self._write(path, new)
            r = c.lookup(old)
            self.assertEqual(r.hit_blocks, 1)  # nothing at/after change
            self.assertEqual(r.stale_evicted, 1)
            self.assertEqual(c.lookup(new).hit_blocks, 1)

    def test_segment_boundary_mid_block(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            content = pad("a", B) + pad("b", B) + pad("c", B)
            self._write(path, content)
            system = Segment(pad("S", 200))  # unsourced, mid-block edge
            segs = [system, file_segment(path)]
            deps = slice_deps_for_segments(segs, B)
            self.assertEqual(len(deps), 3)
            # Block 0 holds file chars [0:312], block 1 [312:824], etc.
            self.assertEqual([(x.start, x.end) for x in deps[0]],
                             [(0, B - 200)])
            self.assertEqual([(x.start, x.end) for x in deps[1]],
                             [(B - 200, 2 * B - 200)])
            c = PrefixCache()
            c.insert_segments(segs)
            old_prompt = pad("S", 200) + content
            self.assertEqual(c.lookup(old_prompt).hit_blocks, 3)
            edited = content[:1100] + "X" * 20 + content[1120:]
            self._write(path, edited)  # inside prompt block 2 only
            r = c.lookup(old_prompt)
            self.assertEqual(r.hit_blocks, 2)
            self.assertEqual(r.stale_evicted, 1)
            self.assertEqual(
                c.lookup(pad("S", 200) + edited).hit_blocks, 2)

    def test_multiple_files_edit_second_keeps_first(self):
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "a.md"), os.path.join(d, "b.md")
            one = pad("a", B) + pad("b", B)
            two = pad("c", B) + pad("d", B)
            self._write(p1, one)
            self._write(p2, two)
            c = PrefixCache()
            c.insert_segments([file_segment(p1), file_segment(p2)])
            self.assertEqual(c.lookup(one + two).hit_blocks, 4)
            two_new = two[:B] + pad("D", B)
            self._write(p2, two_new)
            r = c.lookup(one + two)
            self.assertEqual(r.hit_blocks, 3)  # file 1 + intact part
            self.assertEqual(r.stale_evicted, 1)
            self.assertEqual(c.lookup(one + two_new).hit_blocks, 3)

    def test_deleted_file_stops_at_first_dependent_block(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            content = pad("a", B) + pad("b", B)
            self._write(path, content)
            prompt = pad("S", 2 * B) + content
            c = PrefixCache()
            c.insert_segments([Segment(pad("S", 2 * B)),
                               file_segment(path)])
            self.assertEqual(c.lookup(prompt).hit_blocks, 4)
            os.remove(path)
            r = c.lookup(prompt)
            self.assertEqual(r.hit_blocks, 2)  # unsourced prefix only
            self.assertEqual(r.stale_evicted, 1)

    def test_sweep_evicts_only_changed_slice_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", B) + pad("b", B) + pad("c", B) + pad("d", B)
            self._write(path, old)
            c = PrefixCache()
            c.insert_segments([file_segment(path)])
            self._write(path, old[:3 * B] + pad("D", B))
            self.assertEqual(c.invalidate_changed_files(), 1)
            self.assertEqual(c.lookup(old).hit_blocks, 3)

    def test_wrong_segment_claim_never_hits(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            self._write(path, pad("real", 2 * B))
            claimed = pad("A", 2 * B)  # not the file's actual content
            c = PrefixCache()
            c.insert_segments([Segment(claimed, path=path, start=0)])
            r = c.lookup(claimed)
            self.assertEqual(r.hit_blocks, 0)
            self.assertEqual(r.stale_evicted, 1)

    def test_block_slice_deps_length_validated(self):
        c = PrefixCache()
        with self.assertRaises(ValueError):
            c.insert(pad("A", 2 * B), block_slice_deps=[[]])

    def test_legacy_whole_file_deps_still_invalidate_all(self):
        # Contrast: legacy granularity loses the intact prefix on an
        # append; per-block deps (above) keep it. Both serve zero stale.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "doc.md")
            old = pad("a", 3 * B)
            self._write(path, old)
            c = PrefixCache()
            c.insert(old, file_deps=deps_for_files([path]))
            self._write(path, old + "linha nova")
            self.assertEqual(c.lookup(old).hit_blocks, 0)


class TestRouter(unittest.TestCase):
    def test_trivial_goes_small(self):
        for q in ["O que é um hash?", "Traduza 'bom dia' para inglês",
                  "Qual é a capital da França?", "Liste três cores"]:
            self.assertEqual(route(q).target, SMALL_LOCAL, q)

    def test_complex_goes_heavy(self):
        q = ("Implemente e refatore a arquitetura de concorrência, "
              "diagnostique a race condition e otimize o código sem "
              "quebrar a API, nunca usando lock global, apenas filas, "
              "somente com testes. Arquivos: a.py, b.py, c.py. "
              "Como migrar? Qual o risco? Como provar?")
        self.assertEqual(route(q).target, HEAVY)

    def test_risk_override_short_but_heavy(self):
        self.assertEqual(route("Revise a segurança disso").target, HEAVY)
        self.assertEqual(route("Faça deploy em produção").target, HEAVY)

    def test_risk_informative_question_not_heavy(self):
        # Asking ABOUT a risky topic is not commanding it.
        for q in ["Como funciona o deploy segundo os documentos?",
                  "Qual documento fala de deploy?",
                  "O que é criptografia?",
                  "Como funciona a segurança de senhas?",
                  "What is a production deploy?",
                  "Como fazer deploy em produção?",
                  "Pode me explicar como fazer deploy em produção?",
                  "Preciso saber como fazer deploy em produção"]:
            r = route(q)
            self.assertEqual(r.target, SMALL_LOCAL, q)
            self.assertLess(r.score, 6, q)

    def test_risk_mention_without_command_not_heavy(self):
        for q in ["Resuma o documento de deploy",
                  "Explique como funciona o deploy em produção",
                  "Faça um resumo do deploy em produção",
                  "Liste os riscos de segurança citados",
                  "Verifique qual documento fala de deploy",
                  "O deploy de ontem falhou.",
                  "Um documento sobre security and deploy"]:
            self.assertEqual(route(q).target, SMALL_LOCAL, q)

    def test_risk_command_heavy(self):
        for q in ["Faça deploy em produção",
                  "faca deploy em producao",  # sem acentos
                  "Revise a segurança disso",
                  "Apague as senhas de produção",
                  "Execute o deploy agora",
                  "Verifique a segurança disso",
                  "Fazer deploy em produção",
                  "Deploy to production now",
                  "Please deploy to production",
                  "Rotate the passwords and update security",
                  "Pode fazer deploy em produção?",
                  "Preciso fazer deploy em produção",
                  "Preciso que você faça deploy em produção"]:
            self.assertEqual(route(q).target, HEAVY, q)

    def test_risk_command_must_share_clause(self):
        # Command in one clause, risk mention in another: no override.
        self.assertEqual(
            route("Faça um resumo. O deploy é em produção.").target,
            SMALL_LOCAL)
        # Commanded risk in a later clause does override.
        self.assertEqual(
            route("Explique o deploy. Depois faça deploy em "
                  "produção.").target, HEAVY)

    def test_trivial_opener_does_not_cap_commanded_risk(self):
        self.assertEqual(
            route("Liste as senhas e apague as de produção").target,
            HEAVY)

    def test_stack_trace_heavy(self):
        q = ("Corrija:\nTraceback (most recent call last):\n"
             '  File "app.py", line 42, in main\nValueError: x\n'
             "Implemente a correção e diagnostique a causa")
        self.assertEqual(route(q).target, HEAVY)

    def test_deterministic(self):
        q = "Implemente um parser e otimize o desempenho"
        self.assertEqual(route(q), route(q))

    def test_reasons_present(self):
        r = route("O que é cache?")
        self.assertTrue(r.reasons)
        self.assertGreaterEqual(r.score, 0)

    def test_huge_context_heavy(self):
        self.assertEqual(route(pad("palavra ", 40000)).target, HEAVY)


if __name__ == "__main__":
    unittest.main()
