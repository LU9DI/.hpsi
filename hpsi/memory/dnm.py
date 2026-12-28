"""HPSI DNM P0/P1: Distributed Neural Memory scheduler/residency.

Stdlib-only, transport-agnostic. No paid cloud is contacted by this
module: remote execution is an injected callable, so tests and local
deployments run fully offline. Design rules (docs/dnm-*.md):

* Never fetch an expert per token: remote work is batched across
  sessions sharing an expert, or validated speculative drafts.
* Residency is decided by measured use (frequency + co-occurrence +
  importance), under hard per-tier byte budgets, anti-thrashing.
* Integrity is fail-closed: a block whose SHA-256 does not match its
  manifest entry is never executed.
* Every decision is telemetered (latency, bytes, cost estimate);
  metrics of local memory are kept separate from total memory.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum


class Tier(Enum):
    L1_LOCAL = "l1_local"          # cache local / VRAM-RAM do usuario
    L2_REMOTE_GPU = "l2_remote_gpu"  # expert quente residente remoto
    L3_COLD_STORAGE = "l3_cold"    # bloco frio comprimido distribuido
    L4_RECOVERY = "l4_recovery"    # replica/metadado de recuperacao


class DnmError(RuntimeError):
    pass


class IntegrityError(DnmError):
    pass


@dataclass(frozen=True)
class ExpertBlock:
    expert_id: str
    size_bytes: int
    sha256: str = ""
    essential: bool = False  # fallback offline parcial
    replicas: tuple = ()

    def __post_init__(self):
        if not self.expert_id or self.size_bytes <= 0:
            raise ValueError("expert_id/size_bytes invalidos")


def verify_block(block: ExpertBlock, data: bytes) -> bytes:
    """Fail-closed integrity check before any execution."""
    if len(data) != block.size_bytes:
        raise IntegrityError(
            f"{block.expert_id}: tamanho {len(data)} != {block.size_bytes}")
    if block.sha256 and hashlib.sha256(data).hexdigest() != block.sha256:
        raise IntegrityError(f"{block.expert_id}: sha256 nao confere")
    return data


@dataclass
class _Entry:
    block: ExpertBlock
    tier: Tier
    accesses: int = 0
    last_access: float = 0.0
    placed_at: float = 0.0
    importance: float = 0.0


class ResidencyManager:
    """Expert Residency Manager: onde cada expert mora, sob budget."""

    def __init__(self, budgets: dict, *, cooldown_s: float = 30.0,
                 clock=time.monotonic):
        self.budgets = dict(budgets)
        for tier, budget in self.budgets.items():
            if budget < 0:
                raise ValueError("budget negativo")
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._cooccur: dict[str, dict[str, int]] = {}
        self.evictions = 0
        self.migrations = 0
        self.thrash_blocked = 0

    def _used(self, tier: Tier) -> int:
        return sum(e.block.size_bytes for e in self._entries.values()
                   if e.tier is tier)

    def tier_of(self, expert_id: str):
        e = self._entries.get(expert_id)
        return e.tier if e else None

    def resident_bytes(self, tier: Tier) -> int:
        return self._used(tier)

    def _score(self, e: _Entry, now: float) -> float:
        age = max(now - e.last_access, 1e-9)
        return (e.accesses + 10.0 * e.importance
                + (100.0 if e.block.essential else 0.0)) / age

    def place(self, block: ExpertBlock, tier: Tier,
              importance: float = 0.0) -> bool:
        """Place/move a block; evict lowest-score non-essential entries
        of that tier until it fits. Returns False (no partial state)
        when it cannot fit even after evicting everything evictable."""
        now = self._clock()
        cur = self._entries.get(block.expert_id)
        if cur is not None and cur.tier is tier:
            cur.importance = max(cur.importance, importance)
            return True
        if (cur is not None and now - cur.placed_at < self.cooldown_s
                and not block.essential):
            self.thrash_blocked += 1
            return False
        budget = self.budgets.get(tier, 0)
        if block.size_bytes > budget:
            return False
        used = self._used(tier)
        if cur is not None and cur.tier is tier:
            used -= cur.block.size_bytes
        victims = []
        if used + block.size_bytes > budget:
            cands = sorted(
                (e for e in self._entries.values()
                 if e.tier is tier and not e.block.essential
                 and e.block.expert_id != block.expert_id),
                key=lambda e: self._score(e, now))
            for e in cands:
                if used + block.size_bytes <= budget:
                    break
                victims.append(e)
                used -= e.block.size_bytes
            if used + block.size_bytes > budget:
                return False
        for e in victims:
            del self._entries[e.block.expert_id]
            self.evictions += 1
        if cur is not None:
            self.migrations += 1
            cur.block, cur.tier = block, tier
            cur.placed_at = now
            cur.importance = max(cur.importance, importance)
        else:
            self._entries[block.expert_id] = _Entry(
                block, tier, placed_at=now, last_access=now,
                importance=importance)
        return True

    def record_access(self, expert_ids) -> None:
        now = self._clock()
        ids = list(expert_ids)
        for eid in ids:
            e = self._entries.get(eid)
            if e is not None:
                e.accesses += 1
                e.last_access = now
            for other in ids:
                if other != eid:
                    m = self._cooccur.setdefault(eid, {})
                    m[other] = m.get(other, 0) + 1

    def cooccurring(self, expert_id: str, top: int = 4) -> list:
        m = self._cooccur.get(expert_id, {})
        return [k for k, _ in sorted(m.items(), key=lambda kv: -kv[1])[:top]]

    def promote_hot(self, min_accesses: int = 3) -> list:
        """Move frequently used cold blocks to L2, then L1, if they fit."""
        moved = []
        for e in list(self._entries.values()):
            if e.accesses < min_accesses or e.tier is Tier.L1_LOCAL:
                continue
            target = (Tier.L1_LOCAL if e.tier is Tier.L2_REMOTE_GPU
                      else Tier.L2_REMOTE_GPU)
            # bypass cooldown only upward for proven-hot blocks
            saved, self.cooldown_s = self.cooldown_s, 0.0
            ok = self.place(e.block, target, e.importance)
            self.cooldown_s = saved
            if ok:
                moved.append(e.block.expert_id)
        return moved

    def snapshot(self) -> dict:
        return {
            "tiers": {t.value: {"bytes": self._used(t),
                                "budget": self.budgets.get(t, 0),
                                "experts": sorted(
                                    e.block.expert_id
                                    for e in self._entries.values()
                                    if e.tier is t)}
                      for t in Tier},
            "evictions": self.evictions,
            "migrations": self.migrations,
            "thrash_blocked": self.thrash_blocked,
        }


@dataclass(frozen=True)
class CostBudget:
    max_cost_per_token: float = float("inf")
    remote_cost_per_call: float = 0.0
    remote_cost_per_byte: float = 0.0

    def estimate(self, calls: int, nbytes: int, tokens: int) -> float:
        if tokens <= 0:
            raise ValueError("tokens deve ser > 0")
        return (calls * self.remote_cost_per_call
                + nbytes * self.remote_cost_per_byte) / tokens


class Decision(Enum):
    LOCAL = "local"
    REMOTE_BATCH = "remote_batch"
    QUEUE_FOR_BATCH = "queue_for_batch"
    FALLBACK_LOCAL = "fallback_local"


@dataclass
class Scheduler:
    """Neural Memory Scheduler: local vs remoto em lote, custo/latencia."""
    residency: ResidencyManager
    budget: CostBudget = field(default_factory=CostBudget)
    min_batch_tokens: int = 8
    rtt_ms: float = 50.0
    local_ms_per_token: float = 20.0
    remote_ms_per_token: float = 2.0
    online: bool = True

    def decide(self, expert_id: str, *, batch_tokens: int,
               sessions_sharing: int = 1, payload_bytes: int = 0) -> Decision:
        tier = self.residency.tier_of(expert_id)
        if tier is Tier.L1_LOCAL:
            return Decision.LOCAL
        if not self.online:
            return Decision.FALLBACK_LOCAL
        # Regra dura: nunca remoto por token isolado.
        grouped = batch_tokens >= self.min_batch_tokens or sessions_sharing > 1
        if not grouped:
            return Decision.QUEUE_FOR_BATCH
        est_cost = self.budget.estimate(1, payload_bytes,
                                        max(batch_tokens, 1))
        if est_cost > self.budget.max_cost_per_token:
            return Decision.FALLBACK_LOCAL
        effective = max(batch_tokens, 1) * max(sessions_sharing, 1)
        remote_ms = self.rtt_ms / effective + self.remote_ms_per_token
        if remote_ms >= self.local_ms_per_token and tier is not None:
            return Decision.LOCAL
        return Decision.REMOTE_BATCH

    def prefetch_plan(self, predictions, *, saved_ms: float = 40.0,
                      cost_ms: float = 10.0, min_prob: float = 0.5) -> list:
        """Prefetch com confianca: so quando prob*beneficio > custo.
        Erro de previsao nunca bloqueia: plano e apenas sugestao."""
        plan = []
        for expert_id, prob in predictions:
            if not 0.0 <= prob <= 1.0:
                raise ValueError("prob fora de [0,1]")
            if prob >= min_prob and prob * saved_ms > cost_ms:
                if self.residency.tier_of(expert_id) is not Tier.L1_LOCAL:
                    plan.append((expert_id, prob))
        return sorted(plan, key=lambda kv: -kv[1])


@dataclass(frozen=True)
class RemoteRequest:
    session_id: str
    expert_id: str
    payload: bytes
    tokens: int = 1
    expected_sha256: str = ""


@dataclass
class BatchResult:
    outputs: dict          # (session_id, expert_id) -> bytes
    calls: int
    tokens: int
    bytes_sent: int
    elapsed_s: float
    fallbacks: int = 0

    @property
    def tokens_per_s(self) -> float:
        return self.tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0


class RemoteBatchExecutor:
    """Executa remoto em lote agrupando sessoes pelo mesmo expert.

    ``transport(expert_id, payloads: list[bytes]) -> list[bytes]`` e
    injetado: pode ser processo local, LAN ou nuvem do usuario. Este
    modulo nao contrata nem chama nenhuma nuvem paga.
    """

    def __init__(self, transport, *, local_fallback=None,
                 residency: ResidencyManager = None, clock=time.perf_counter):
        self.transport = transport
        self.local_fallback = local_fallback
        self.residency = residency
        self._clock = clock
        self.total_calls = 0
        self.total_tokens = 0
        self.total_bytes = 0
        self.total_fallbacks = 0

    def execute(self, requests) -> BatchResult:
        reqs = list(requests)
        if not reqs:
            raise ValueError("lote vazio")
        groups: dict[str, list] = {}
        for r in reqs:
            if r.tokens <= 0:
                raise ValueError("tokens deve ser > 0")
            groups.setdefault(r.expert_id, []).append(r)
        outputs, calls, fallbacks = {}, 0, 0
        start = self._clock()
        for expert_id, group in groups.items():
            payloads = [r.payload for r in group]
            try:
                results = list(self.transport(expert_id, payloads))
                calls += 1
                if len(results) != len(group):
                    raise DnmError("transporte devolveu lote de tamanho errado")
            except Exception:
                if self.local_fallback is None:
                    raise
                results = [self.local_fallback(expert_id, p)
                           for p in payloads]
                fallbacks += len(group)
            for r, out in zip(group, results):
                if r.expected_sha256 and \
                        hashlib.sha256(out).hexdigest() != r.expected_sha256:
                    raise IntegrityError(
                        f"{expert_id}: saida remota nao confere (fail-closed)")
                outputs[(r.session_id, expert_id)] = out
            if self.residency is not None:
                self.residency.record_access([expert_id])
        elapsed = max(self._clock() - start, 1e-9)
        tokens = sum(r.tokens for r in reqs)
        nbytes = sum(len(r.payload) for r in reqs)
        self.total_calls += calls
        self.total_tokens += tokens
        self.total_bytes += nbytes
        self.total_fallbacks += fallbacks
        return BatchResult(outputs, calls, tokens, nbytes, elapsed, fallbacks)

    def telemetry(self) -> dict:
        return {"calls": self.total_calls, "tokens": self.total_tokens,
                "bytes_sent": self.total_bytes,
                "fallbacks": self.total_fallbacks,
                "tokens_per_call": (self.total_tokens / self.total_calls
                                    if self.total_calls else 0.0)}
