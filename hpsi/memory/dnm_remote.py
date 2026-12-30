"""HPSI DNM v2: Remote Full-Forward + speculative decoding exato.

Produto minimo real (stdlib-only, sem nuvem paga):

* Servidor: modelo-alvo RESIDENTE (callable ``forward(tokens) ->
  logits por posicao`` injetado). Um forward inteiro por rajada;
  nunca fetch de pesos por token/camada (KILL medido 27/12/2026).
* Cliente: draft local propoe K tokens; UMA ida-e-volta por rajada.
* Exatidao estatistica sem enviar distribuicoes: truque de Gumbel
  com seed compartilhada. Draft amostra x = argmax(log q + g) e o
  servidor, regenerando o mesmo vetor g da seed, calcula
  y = argmax(log p + g). Se x == y aceita; senao y e o token
  corrigido. A distribuicao de y e exatamente p. A aceitacao do
  acoplamento de Gumbel fica um pouco abaixo do otimo
  sum(min(p, q)) do rejection sampling classico (medido em teste:
  0,626 vs 0,652, ~96% do otimo) -- preco de nao enviar as
  distribuicoes inteiras pelo fio. Nada truncado:
  top-k/top-10 enviesaria (TV 0,236 medido) e e recusado aqui.
* Telemetria obrigatoria: rajadas, aceitos, alpha empirico,
  RTT p50/p95, tok/s por sessao, bytes no fio.
* Fail-closed: handshake com versao de protocolo + model_id;
  divergencia recusa a sessao. Erro do servidor nunca vira token.

Fronteira: arquivos/execucao locais; so o minimo atravessa,
com redacao local de segredos, TLS e auth fora de loopback
(fail-closed), retencao zero no servidor (forward e descarte).

Perfis honestos (medidos/simulados 27-28/12/2026): RTT ~50 ms ->
35-49 tok/s; 99 tok/s so edge RTT<=20 ms + alpha>=0,84 (KILL com
draft generico alpha=0,722 e destilado 0,684). Este modulo nao
promete 99; ele mede.

Geradores de candidatos (mesma verificacao exata remota):
* PADRAO: Prompt Lookup / N-gram (``generate_default`` /
  ``generate_prompt_lookup``): zero treino, CPU, sem VRAM, copia
  a continuacao de uma ocorrencia anterior do sufixo do
  contexto. Proposta deterministica nao quebra a exatidao: o
  token emitido e sempre argmax(log p + g) do alvo; o candidato
  so decide se houve acerto (aceito) ou correcao.
* Baseline zero-draft K=0 (``generate_baseline`` ou
  ``generate(None, ..., burst_k=0)``): sem draft, 1 RTT por
  token, alvo direto. Regua obrigatoria: qualquer proposer so
  vale se ganhar do K=0 em tok/s liquido no mesmo alvo/RTT.
* Draft neural local (``generate``): CONGELADO (KILL medido
  28/12/2026, Kaggle T4x2, Qwen3-1.7B -> Qwen3-8B FP16, mesma
  regua/prompts): K=0 12,55 tok/s, Prompt Lookup K=5 16,63
  tok/s (1,325x), draft neural K=4 11,91 tok/s (0,949x do K=0,
  -28,4% vs lookup). So volta com opt-in explicito
  (``allow_frozen_draft=True``) e apos isolar tempo por rajada
  vs alpha por posicao; sem isso, recusado fail-closed.
"""
from __future__ import annotations

import hmac
import json
import math
import re
import ssl
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

PROTOCOL = "hpsi-dnm-remote/1"
DEFAULT_PROPOSER = "prompt_lookup"
DRAFT_NEURAL_FROZEN = True
# Evidencia do congelamento (28/12/2026, Kaggle T4x2,
# Qwen3-1.7B -> Qwen3-8B FP16, 3 prompts x 96, greedy exato):
MEASURED_TOK_S = {"k0": 12.55, "prompt_lookup_k5": 16.63,
                  "draft_neural_k4": 11.91}
_MAX_FRAME = 64 << 20


class DnmRemoteError(RuntimeError):
    pass


# ---------------------------------------------------------------- privacy
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,}|AKIA[A-Z0-9]{16})\b"),
    re.compile(r"(?im)^\s*([A-Za-z_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|AUTH|JWT|SESSION|BEARER|DSN|CONNECTION_STRING)[A-Za-z_]*)\s*=\s*\S+"),
    re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|password|passwd|secret|cookie|jwt|session|bearer|dsn|connection[_-]?string|auth[_-]?token|(?<![A-Za-z])auth(?![A-Za-z]))\b\s*[:=]\s*[^\s,;]+"),
    re.compile(r"(?i)\b([A-Za-z][A-Za-z0-9_.-]*_key)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"(?:^|[\s'\"])(?:[^\s'\"]*/)?\.env(?:\.[A-Za-z0-9_-]+)?\b"),
)
# Sensitive dict keys: credential words as a name segment, plus any
# key ending in the `_key` suffix (signing_key, custom_key). The
# exact `auth_token` key is exempted in redact_payload: it is the
# handshake credential itself, sent only over the TLS/auth channel.
_SECRET_KEY = re.compile(
    r"(?i)^(?:.*(?:api[_-]?key|access[_-]?token|secret|password|"
    r"passwd|credential|authorization|cookie|jwt|session|bearer|"
    r"dsn|connection[_-]?string).*|(?:.*[_-])?auth(?:[_-].*)?|"
    r".*_key|(?:.*[_-])?token)$|(?-i:^.*[a-z](?:Key|Token)$)")


def redact_text(text: str) -> tuple[str, int]:
    """Local redaction before anything crosses to the cloud.

    Zero-secret rule: credential-shaped values and .env references
    are replaced locally; the count is telemetry, never the value."""
    out, total = str(text), 0
    for pat in _SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED]", out)
        total += n
    return out, total


def redact_payload(obj):
    """Recursively redact strings / secret-shaped keys in a payload."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        out, total = {}, 0
        for k, v in obj.items():
            if _SECRET_KEY.search(str(k)) and k != "auth_token":
                out[k], total = "[REDACTED]", total + 1
            else:
                out[k], n = redact_payload(v)
                total += n
        return out, total
    if isinstance(obj, (list, tuple)):
        out, total = [], 0
        for v in obj:
            rv, n = redact_payload(v)
            out.append(rv); total += n
        return out, total
    return obj, 0


def make_server_tls_context(certfile: str, keyfile: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile, keyfile)
    return ctx


def make_client_tls_context(cafile: str | None = None, *,
                            check_hostname: bool = True) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=cafile)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if not check_hostname:
        ctx.check_hostname = False
    return ctx


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost")


# ---------------------------------------------------------------- math
def _log_softmax(logits):
    vals = [float(x) for x in logits]
    # Fail-closed: NaN/+inf/-inf logits are refused, never sampled
    # from (a NaN would silently poison argmax/log-softmax and the
    # emitted token would no longer follow the target distribution).
    if not vals or any(not math.isfinite(x) for x in vals):
        raise ValueError("logits devem ser finitos (NaN/inf recusados)")
    m = max(vals)
    s = sum(math.exp(x - m) for x in vals)
    log_z = m + math.log(s)
    return [x - log_z for x in vals]


def _gumbel_vector(rng: random.Random, n: int):
    out = []
    for _ in range(n):
        u = rng.random()
        while u <= 0.0 or u >= 1.0:
            u = rng.random()
        out.append(-math.log(-math.log(u)))
    return out


def gumbel_sample(logits, seed: int, position: int = 0) -> int:
    """Amostra exata de softmax(logits) via Gumbel-max com seed.

    ``position`` separa os vetores de ruido de cada posicao da
    rajada: cliente (draft) e servidor (alvo) derivam o mesmo g.
    Logits NaN/inf sao recusados com ValueError (fail-closed).
    """
    if not logits:
        raise ValueError("logits vazios")
    rng = random.Random((int(seed) * 1000003) ^ (position + 0x9E3779B9))
    logp = _log_softmax(logits)
    g = _gumbel_vector(rng, len(logp))
    return max(range(len(logp)), key=lambda i: logp[i] + g[i])


def acceptance_alpha(p_logits, q_logits) -> float:
    """alpha = sum(min(p, q)) = 1 - TV(p, q)."""
    if len(p_logits) != len(q_logits) or not p_logits:
        raise ValueError("distribuicoes incompativeis")
    lp = _log_softmax(p_logits)
    lq = _log_softmax(q_logits)
    return sum(min(math.exp(a), math.exp(b)) for a, b in zip(lp, lq))


@dataclass(frozen=True)
class VerifyResult:
    accepted: int          # tokens do draft aceitos (prefixo)
    correction: int        # token do alvo apos o prefixo aceito (bonus se tudo aceito)
    alpha_mean: float      # alpha teorico medio nas posicoes verificadas

    @property
    def tokens(self) -> int:
        return self.accepted + 1


def verify_burst(target_logits, draft_tokens, seed: int) -> VerifyResult:
    """Verifica uma rajada contra os logits do alvo (forward inteiro).

    ``target_logits[i]`` e a distribuicao do alvo para a posicao do
    draft ``i``; ``target_logits[len(draft)]`` gera o bonus quando
    tudo e aceito. Exato: o token emitido em cada posicao segue p.
    """
    draft = list(draft_tokens)
    if len(target_logits) < len(draft) + 1:
        raise ValueError("logits insuficientes para rajada + bonus")
    for i, tok in enumerate(draft):
        y = gumbel_sample(target_logits[i], seed, i)
        if y != tok:
            return VerifyResult(i, y, 0.0)
    bonus = gumbel_sample(target_logits[len(draft)], seed, len(draft))
    return VerifyResult(len(draft), bonus, 0.0)


# Default seguro: esquecer stop_tokens NAO desliga o filtro.
# IDs Qwen chatml medidos no bug 28/12/2026 (<|im_end|>, <|endoftext|>).
# Outro tokenizador: passe stop_tokens explicito; () explicito desliga
# de forma intencional e auditavel no chamador.
DEFAULT_STOP_TOKENS = frozenset({151643, 151645})


def prompt_lookup_candidates(context, k: int, *, max_ngram: int = 10,
                             min_ngram: int = 1,
                             stop_tokens=None) -> list:
    """Prompt Lookup: candidatos K sem treino, so CPU/N-gram.

    Procura a ocorrencia anterior mais recente do sufixo do
    contexto (do maior N-gram para o menor) e propoe os tokens
    que a seguiam, ate ``k``. Sem ocorrencia com continuacao,
    devolve [] -- a rajada vira K=0 naquela rodada (so o bonus
    exato do alvo), nunca um chute. A proposta e deterministica;
    a exatidao vem da verificacao remota (Gumbel compartilhado),
    nao do gerador de candidatos.

    ``stop_tokens``: tokens de parada (EOS/<|im_end|> etc.) nunca
    sao propostos -- a continuacao e truncada antes deles. Sem
    isso o lookup copia o EOS do template do prompt (ex.: o
    <|im_end|> do chatml) e um servidor que trate EOG rascunhado
    como fim aceita/encerra fora da verificacao (bug medido
    28/12/2026 no llama.cpp ngram-simple: token divergente era
    151643 com abs_diff de logprob 19,4 vs K=0).
    """
    if stop_tokens is None:
        stop_tokens = DEFAULT_STOP_TOKENS
    ctx = list(context)
    if k <= 0 or not ctx:
        return []
    if max_ngram < 1 or min_ngram < 1 or min_ngram > max_ngram:
        raise ValueError("min_ngram/max_ngram invalidos")
    for n in range(min(max_ngram, len(ctx)), min_ngram - 1, -1):
        suffix = ctx[-n:]
        # ocorrencia anterior: comeca antes do sufixo e tem
        # pelo menos 1 token de continuacao apos o match.
        for start in range(len(ctx) - n - 1, -1, -1):
            if ctx[start:start + n] == suffix:
                cont = ctx[start + n:start + n + k]
                if stop_tokens:
                    cut = next((i for i, t in enumerate(cont)
                                if t in stop_tokens), None)
                    if cut is not None:
                        cont = cont[:cut]
                if cont:
                    return list(cont)
                # continuacao so tinha stop token: tenta
                # ocorrencia/N-gram menor em vez de propor EOS
    return []


# ---------------------------------------------------------------- wire
def _send(sock: socket.socket, obj: dict) -> int:
    data = json.dumps(obj, separators=(",", ":")).encode()
    if len(data) > _MAX_FRAME:
        raise DnmRemoteError("frame grande demais")
    sock.sendall(struct.pack(">I", len(data)) + data)
    return len(data) + 4


def _recv(sock: socket.socket):
    head = _read_exact(sock, 4)
    (n,) = struct.unpack(">I", head)
    if n > _MAX_FRAME:
        raise DnmRemoteError("frame grande demais")
    data = _read_exact(sock, n)
    return json.loads(data.decode()), n + 4


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise DnmRemoteError("conexao fechada pelo par")
        buf += chunk
    return bytes(buf)


# ---------------------------------------------------------------- server
class RemoteForwardServer:
    """Modelo-alvo residente; um forward inteiro por rajada.

    ``forward(tokens: list[int]) -> list[list[float]]`` devolve os
    logits de cada posicao (logits[i] prediz o token apos tokens[i],
    convencao causal padrao: para verificar draft apos ``prefix``,
    chamamos forward(prefix + draft) e usamos as ultimas K+1 linhas).
    """

    def __init__(self, forward, *, model_id: str, host="127.0.0.1", port=0,
                 auth_token: str | None = None,
                 tls_context: ssl.SSLContext | None = None):
        if not model_id:
            raise ValueError("model_id obrigatorio")
        if not _is_loopback(host) and (tls_context is None or not auth_token):
            raise ValueError(
                "host nao-loopback exige TLS + auth_token (fail-closed)")
        self.forward = forward
        self.model_id = model_id
        self.host, self.port = host, port
        self._auth_token = auth_token
        self._tls_context = tls_context
        self.forwards = 0
        self.tokens_verified = 0
        self._sock = None
        self._thread = None
        self._stop = threading.Event()
        # Active client connections + handler threads, tracked so
        # stop() can close them instead of leaving handlers blocked
        # in recv on sockets nobody owns.
        self._conns = set()
        self._handler_threads = set()
        self._conns_lock = threading.Lock()

    def start(self):
        self._stop.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Para o listener e fecha as conexoes ativas rastreadas.

        Idempotente. shutdown+close em cada socket de cliente
        acorda handlers bloqueados em recv (close sozinho pode nao
        acordar); threads sao aguardadas com teto total de ~2s,
        nunca para sempre. Apos stop(), nenhuma conexao rastreada
        continua aberta nem handler continua vivo (salvo handler
        preso dentro do forward injetado, que nao e interrompivel).
        """
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try: sock.close()
            except OSError: pass
        with self._conns_lock:
            conns = list(self._conns)
        for conn in conns:
            try: conn.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            try: conn.close()
            except OSError: pass
        deadline = time.monotonic() + 2.0
        threads = [self._thread] if self._thread is not None else []
        with self._conns_lock:
            threads += list(self._handler_threads)
        for th in threads:
            if (th is not threading.current_thread()
                    and th.ident is not None):
                th.join(timeout=max(0.0, deadline - time.monotonic()))
        self._thread = None

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            th = threading.Thread(target=self._handle, args=(conn,),
                                  daemon=True)
            with self._conns_lock:
                # Register-or-refuse atomically w.r.t. stop(): a
                # connection accepted while stop() runs is either
                # in stop()'s snapshot or refused here, never leaked.
                if self._stop.is_set():
                    conn.close()
                    break
                self._conns.add(conn)
                self._handler_threads.add(th)
                th.start()

    def _handle(self, conn):
        raw = conn
        try:
            if self._tls_context is not None:
                conn = self._tls_context.wrap_socket(conn, server_side=True)
                with self._conns_lock:
                    self._conns.discard(raw)
                    self._conns.add(conn)
            authenticated = self._auth_token is None
            with conn:
                while not self._stop.is_set():
                    req, _ = _recv(conn)
                    resp, authenticated = self._dispatch(req, authenticated)
                    _send(conn, resp)
        except (DnmRemoteError, OSError, ValueError):
            return
        finally:
            with self._conns_lock:
                self._conns.discard(raw)
                self._conns.discard(conn)
                self._handler_threads.discard(threading.current_thread())
            for s in (conn, raw):
                try: s.close()
                except OSError: pass

    def _dispatch(self, req: dict, authenticated: bool = True):
        try:
            op = req.get("op")
            if op == "hello":
                if req.get("protocol") != PROTOCOL:
                    return {"ok": False, "error": "protocolo incompativel"}, authenticated
                if self._auth_token is not None:
                    given = str(req.get("auth_token", ""))
                    if not hmac.compare_digest(given, self._auth_token):
                        return {"ok": False, "error": "auth recusada"}, False
                    authenticated = True
                return ({"ok": True, "protocol": PROTOCOL,
                         "model_id": self.model_id}, authenticated)
            if op in ("verify", "forward") and not authenticated:
                return {"ok": False, "error": "auth obrigatoria"}, False
            if op == "verify":
                prefix = [int(t) for t in req["prefix"]]
                draft = [int(t) for t in req["draft"]]
                seed = int(req["seed"])
                if not prefix:
                    return {"ok": False, "error": "prefix vazio"}, authenticated
                logits = self.forward(prefix + draft)
                self.forwards += 1
                self.tokens_verified += len(draft)
                # linhas que predizem draft[0..K-1] e o bonus
                rows = logits[len(prefix) - 1:]
                if len(rows) < len(draft) + 1:
                    return {"ok": False, "error": "forward curto demais"}, authenticated
                r = verify_burst(rows, draft, seed)
                return ({"ok": True, "accepted": r.accepted,
                         "correction": r.correction}, authenticated)
            if op == "forward":
                tokens = [int(t) for t in req["tokens"]]
                rows = [[float(x) for x in row]
                        for row in self.forward(tokens)]
                # Fail-closed: NaN/inf nunca atravessa o fio como
                # se fosse distribuicao valida (JSON nem os admite).
                if any(not math.isfinite(x) for row in rows for x in row):
                    return ({"ok": False,
                             "error": "logits nao-finitos recusados"},
                            authenticated)
                self.forwards += 1
                return ({"ok": True, "logits": rows}, authenticated)
            return {"ok": False, "error": f"op desconhecida: {op!r}"}, authenticated
        except Exception as exc:  # fail-closed: erro nunca vira token
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, authenticated


# ---------------------------------------------------------------- client
@dataclass
class Telemetry:
    bursts: int = 0
    draft_tokens: int = 0
    accepted_tokens: int = 0
    emitted_tokens: int = 0
    bytes_sent: int = 0
    bytes_recv: int = 0
    redactions: int = 0
    lookup_bursts: int = 0   # rajadas propostas via Prompt Lookup
    lookup_hits: int = 0     # rajadas lookup com >=1 candidato
    rtt_ms: list = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def alpha_empirical(self) -> float:
        return (self.accepted_tokens / self.draft_tokens
                if self.draft_tokens else 0.0)

    @property
    def tokens_per_s(self) -> float:
        return self.emitted_tokens / self.elapsed_s if self.elapsed_s else 0.0

    def _pct(self, q):
        if not self.rtt_ms:
            return 0.0
        xs = sorted(self.rtt_ms)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    def snapshot(self) -> dict:
        return {
            "bursts": self.bursts,
            "draft_tokens": self.draft_tokens,
            "accepted_tokens": self.accepted_tokens,
            "emitted_tokens": self.emitted_tokens,
            "alpha_empirical": round(self.alpha_empirical, 4),
            "tokens_per_burst": (round(self.emitted_tokens / self.bursts, 3)
                                 if self.bursts else 0.0),
            "rtt_p50_ms": round(self._pct(0.50), 3),
            "rtt_p95_ms": round(self._pct(0.95), 3),
            "tokens_per_s": round(self.tokens_per_s, 2),
            "bytes_sent": self.bytes_sent,
            "bytes_recv": self.bytes_recv,
            "redactions": self.redactions,
            "lookup_bursts": self.lookup_bursts,
            "lookup_hits": self.lookup_hits,
            "lookup_hit_rate": (round(self.lookup_hits / self.lookup_bursts, 4)
                                if self.lookup_bursts else 0.0),
        }


class RemoteForwardClient:
    """Draft local + verificacao remota exata, 1 RTT por rajada."""

    def __init__(self, host, port, *, expect_model_id=None, timeout=30.0,
                 auth_token: str | None = None,
                 tls_context: ssl.SSLContext | None = None,
                 server_hostname: str | None = None,
                 redact_outgoing: bool = True):
        if not _is_loopback(host) and (tls_context is None or not auth_token):
            raise ValueError(
                "host nao-loopback exige TLS + auth_token (fail-closed)")
        raw = socket.create_connection((host, port), timeout=timeout)
        self._sock = (tls_context.wrap_socket(
            raw, server_hostname=server_hostname or host)
            if tls_context is not None else raw)
        self.telemetry = Telemetry()
        self._redact_outgoing = redact_outgoing
        hello = {"op": "hello", "protocol": PROTOCOL}
        if auth_token:
            hello["auth_token"] = auth_token
        resp = self._call(hello)
        if resp.get("protocol") != PROTOCOL:
            raise DnmRemoteError("protocolo incompativel com o servidor")
        self.model_id = resp.get("model_id")
        if expect_model_id and self.model_id != expect_model_id:
            raise DnmRemoteError(
                f"model_id {self.model_id!r} != esperado {expect_model_id!r}")

    def close(self):
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _call(self, req: dict) -> dict:
        if self._redact_outgoing:
            req, n = redact_payload(req)
            self.telemetry.redactions += n
        t0 = time.perf_counter()
        sent = _send(self._sock, req)
        resp, recv = _recv(self._sock)
        rtt = (time.perf_counter() - t0) * 1000.0
        tel = self.telemetry
        tel.bytes_sent += sent
        tel.bytes_recv += recv
        if req.get("op") == "verify":
            tel.rtt_ms.append(rtt)
        if not resp.get("ok"):
            raise DnmRemoteError(resp.get("error", "erro remoto"))
        return resp

    def verify(self, prefix, draft, seed: int) -> VerifyResult:
        resp = self._call({"op": "verify", "prefix": list(prefix),
                           "draft": list(draft), "seed": int(seed)})
        tel = self.telemetry
        tel.bursts += 1
        tel.draft_tokens += len(draft)
        tel.accepted_tokens += resp["accepted"]
        tel.emitted_tokens += resp["accepted"] + 1
        return VerifyResult(resp["accepted"], resp["correction"], 0.0)

    def _generate(self, prompt, *, max_tokens: int, burst_k: int,
                  seed: int, proposer) -> list:
        """Loop comum: proposer(context, k, burst_seed) -> draft.

        A verificacao remota exata e identica para qualquer
        gerador (draft neural, Prompt Lookup ou K=0 vazio):
        aceitos + 1 correcao/bonus por rajada, 1 RTT por rajada.
        """
        if max_tokens <= 0 or burst_k < 0:
            raise ValueError("max_tokens > 0 e burst_k >= 0")
        context = list(prompt)
        if not context:
            raise ValueError("prompt vazio")
        out = []
        rng = random.Random(seed)
        t0 = time.perf_counter()
        while len(out) < max_tokens:
            k = min(burst_k, max_tokens - len(out))
            burst_seed = rng.randrange(1 << 62)
            draft = proposer(list(context), k, burst_seed)
            if len(draft) > k:
                raise DnmRemoteError("proposer devolveu candidatos > K")
            r = self.verify(context, draft, burst_seed)
            emitted = draft[:r.accepted] + [r.correction]
            context += emitted
            out += emitted
        self.telemetry.elapsed_s += time.perf_counter() - t0
        return out[:max_tokens]

    def generate(self, draft_forward, prompt, *, max_tokens: int,
                 burst_k: int = 8, seed: int = 0,
                 allow_frozen_draft: bool = False) -> list:
        """Gera ate ``max_tokens`` novos tokens com draft neural.

        CONGELADO: o draft neural atual perdeu ate para o K=0
        (11,91 vs 12,55 tok/s; lookup 16,63). Sem
        ``allow_frozen_draft=True`` explicito, recusa -- o
        proposer padrao e Prompt Lookup (``generate_default``).
        Reabrir exige isolar tempo por rajada vs alpha por
        posicao e ganhar do K=0/lookup na mesma regua.

        ``draft_forward(tokens) -> logits`` e o modelo local pequeno
        (mesma convencao causal). Cada rajada: draft amostra K tokens
        com Gumbel(seed, posicao), servidor verifica com o mesmo
        ruido; aceitos + 1 correcao/bonus entram no contexto.

        ``burst_k=0`` e o baseline zero-draft: ``draft_forward``
        pode ser None, nenhum candidato e proposto e cada token
        custa 1 RTT (alvo direto, exato). E a regua contra a qual
        draft/lookup precisam provar ganho liquido.
        """
        if burst_k == 0:
            return self._generate(prompt, max_tokens=max_tokens,
                                  burst_k=0, seed=seed,
                                  proposer=lambda ctx, k, s: [])
        if draft_forward is None:
            raise ValueError("draft_forward obrigatorio com burst_k > 0")
        if DRAFT_NEURAL_FROZEN and not allow_frozen_draft:
            raise DnmRemoteError(
                "draft neural congelado (KILL medido: 11,91 tok/s "
                "< K=0 12,55 < lookup 16,63); use generate_default "
                "(Prompt Lookup) ou allow_frozen_draft=True apos "
                "isolar tempo/rajada vs alpha por posicao")

        def propose(context, k, burst_seed):
            draft, draft_ctx = [], list(context)
            for i in range(k):
                logits = draft_forward(draft_ctx)
                tok = gumbel_sample(logits[-1], burst_seed, i)
                draft.append(tok)
                draft_ctx.append(tok)
            return draft

        return self._generate(prompt, max_tokens=max_tokens,
                              burst_k=burst_k, seed=seed, proposer=propose)

    def generate_baseline(self, prompt, *, max_tokens: int,
                          seed: int = 0) -> list:
        """Baseline K=0: alvo remoto direto, sem draft/lookup.

        Mede o tok/s que qualquer gerador de candidatos precisa
        superar no mesmo alvo/RTT (prefix caching e otimizacao do
        servidor; aqui o cliente manda o prefixo a cada token)."""
        return self.generate(None, prompt, max_tokens=max_tokens,
                             burst_k=0, seed=seed)

    def generate_prompt_lookup(self, prompt, *, max_tokens: int,
                               burst_k: int = 8, seed: int = 0,
                               max_ngram: int = 10,
                               min_ngram: int = 1,
                               stop_tokens=None) -> list:
        """Prompt Lookup local (zero treino, CPU) + verificacao exata.

        Candidatos vem de ``prompt_lookup_candidates`` sobre
        prompt+gerado; rajada sem match degrada para K=0 naquela
        rodada. Telemetria registra hit-rate do lookup alem de
        alpha/tok/s, para comparar com draft neural e baseline.
        """
        if burst_k <= 0:
            raise ValueError("burst_k deve ser > 0 no Prompt Lookup")

        def propose(context, k, burst_seed):
            draft = prompt_lookup_candidates(
                context, k, max_ngram=max_ngram, min_ngram=min_ngram,
                stop_tokens=stop_tokens)
            tel = self.telemetry
            tel.lookup_bursts += 1
            if draft:
                tel.lookup_hits += 1
            return draft

        return self._generate(prompt, max_tokens=max_tokens,
                              burst_k=burst_k, seed=seed, proposer=propose)

    def generate_default(self, prompt, *, max_tokens: int,
                         burst_k: int = 5, seed: int = 0,
                         max_ngram: int = 10,
                         min_ngram: int = 1,
                         stop_tokens=None) -> list:
        """Proposer padrao: Prompt Lookup (K=5, config medida).

        Medido 28/12/2026: 16,63 tok/s = 1,325x o K=0 (12,55),
        zero treino/VRAM. Draft neural segue congelado; K=0
        (``generate_baseline``) segue a regua de comparacao.
        """
        assert DEFAULT_PROPOSER == "prompt_lookup"
        return self.generate_prompt_lookup(
            prompt, max_tokens=max_tokens, burst_k=burst_k,
            seed=seed, max_ngram=max_ngram, min_ngram=min_ngram,
            stop_tokens=stop_tokens)
