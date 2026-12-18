"""Continuous (iteration-level) batching scheduler, opt-in, fail-closed.

Why: the queued greedy loop (night7) generates one sequence at a time and
the paged KV cache (night12) can share/fork blocks, but nothing decides
*which* requests run together under a hard KV-token budget. Static batching
waits for the slowest sequence in a batch and idles slots; continuous
batching admits a new request the step a slot/KV frees, and chunked prefill
bounds how much prompt work one step may do so decode is never starved by a
long prompt. On a small PC the KV budget -- not the batch size -- is the
binding constraint, so admission is budgeted in KV tokens, not sequences
alone.

Semantics (deterministic, pure logic; no model is executed here):
- A request needs ``prompt_tokens`` of prefill, then one decode step per
  generated token. Its resident KV is ``prompt + generated`` tokens while
  admitted.
- Each ``step()``: (1) decode every RUNNING request once (decode priority);
  (2) spend the remaining per-step token budget on chunked prefill of
  admitted PREFILL requests, then admit WAITING requests in strict FCFS
  order while sequence-slot and KV budgets allow.
- If decode growth would exceed the KV budget, the youngest RUNNING
  request is preempted (recompute semantics: KV freed, generated count
  kept, it must re-prefill ``prompt + generated`` tokens before resuming).
  The oldest request is never preempted by a younger one, so at least one
  request always makes progress (no livelock) provided it individually
  fits the budget -- which ``submit`` enforces fail-closed.
- Opt-in: constructing with ``enabled=False`` (the default) raises, so
  importing this module never changes existing single-sequence behaviour.

Non-claims: scheduling policy only. No quality, latency, throughput-on-real
-hardware, or 7B claim; all numbers in the benchmark are synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class _State(Enum):
    WAITING = "waiting"
    PREFILL = "prefill"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(frozen=True)
class BatchRequest:
    request_id: str
    prompt_tokens: int
    max_new_tokens: int


@dataclass
class _Entry:
    req: BatchRequest
    state: _State = _State.WAITING
    generated: int = 0
    prefilled: int = 0  # tokens of (prompt+generated) already re/prefilled
    admitted_seq: int = -1  # admission order; higher = younger
    finish_step: int = -1
    first_token_step: int = -1


@dataclass(frozen=True)
class StepReport:
    step: int
    decoded_ids: tuple[str, ...]
    prefill_tokens: int
    admitted_ids: tuple[str, ...]
    preempted_ids: tuple[str, ...]
    finished_ids: tuple[str, ...]
    kv_tokens: int
    running: int


@dataclass
class SchedulerStats:
    steps: int = 0
    preemptions: int = 0
    kv_peak: int = 0
    decode_tokens: int = 0
    prefill_tokens: int = 0
    finished: int = 0


class ContinuousBatchScheduler:
    """Iteration-level scheduler under a hard KV-token budget."""

    def __init__(
        self,
        *,
        max_batch_seqs: int,
        max_kv_tokens: int,
        max_step_tokens: int,
        enabled: bool = False,
    ) -> None:
        if not enabled:
            raise ValueError(
                "continuous batching is opt-in: pass enabled=True "
                "(default single-sequence behaviour is unchanged)"
            )
        for name, value in (
            ("max_batch_seqs", max_batch_seqs),
            ("max_kv_tokens", max_kv_tokens),
            ("max_step_tokens", max_step_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        self.max_batch_seqs = max_batch_seqs
        self.max_kv_tokens = max_kv_tokens
        self.max_step_tokens = max_step_tokens
        self._entries: dict[str, _Entry] = {}
        self._queue: list[str] = []  # FCFS waiting ids
        self._admit_counter = 0
        self.stats = SchedulerStats()

    # -- admission ------------------------------------------------------
    def submit(self, req: BatchRequest) -> None:
        if not req.request_id:
            raise ValueError("request_id must be non-empty")
        if req.request_id in self._entries:
            raise ValueError(f"duplicate request_id {req.request_id!r}")
        for name, value in (
            ("prompt_tokens", req.prompt_tokens),
            ("max_new_tokens", req.max_new_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        # Fail-closed: a request that can never fit alone is rejected at
        # submit time instead of deadlocking the queue forever.
        if req.prompt_tokens + req.max_new_tokens > self.max_kv_tokens:
            raise ValueError(
                f"request {req.request_id!r} needs "
                f"{req.prompt_tokens + req.max_new_tokens} KV tokens > "
                f"budget {self.max_kv_tokens}; rejected"
            )
        self._entries[req.request_id] = _Entry(req=req)
        self._queue.append(req.request_id)

    # -- introspection --------------------------------------------------
    def _kv_tokens(self) -> int:
        return sum(
            e.req.prompt_tokens + e.generated
            for e in self._entries.values()
            if e.state in (_State.PREFILL, _State.RUNNING)
        )

    def _active(self) -> list[_Entry]:
        return [
            e for e in self._entries.values()
            if e.state in (_State.PREFILL, _State.RUNNING)
        ]

    @property
    def done(self) -> bool:
        return all(e.state is _State.FINISHED for e in self._entries.values())

    def finish_step(self, request_id: str) -> int:
        return self._entries[request_id].finish_step

    def first_token_step(self, request_id: str) -> int:
        return self._entries[request_id].first_token_step

    # -- core -----------------------------------------------------------
    def step(self) -> StepReport:
        if self.done:
            raise RuntimeError("step() called with no unfinished requests")
        self.stats.steps += 1
        step = self.stats.steps
        budget = self.max_step_tokens
        decoded: list[str] = []
        finished: list[str] = []
        preempted: list[str] = []
        admitted: list[str] = []
        prefill_done = 0

        # (1) Decode first: one token per RUNNING request, oldest first.
        # Growth is checked before each token; preempt youngest others
        # until it fits. The oldest running request always fits alone
        # (submit invariant), so this terminates with progress.
        running = sorted(
            (e for e in self._active() if e.state is _State.RUNNING),
            key=lambda e: e.admitted_seq,
        )
        for entry in running:
            if entry.state is not _State.RUNNING:
                continue  # preempted earlier in this step
            if budget <= 0:
                break
            while self._kv_tokens() + 1 > self.max_kv_tokens:
                victims = [
                    e for e in self._active()
                    if e is not entry and e.admitted_seq > entry.admitted_seq
                ]
                if not victims:  # cannot happen given submit invariant
                    raise RuntimeError("KV budget exceeded with no victim")
                victim = max(victims, key=lambda e: e.admitted_seq)
                victim.state = _State.WAITING
                victim.prefilled = 0
                # Resume priority ahead of never-admitted requests,
                # oldest preempted first.
                pos = 0
                while pos < len(self._queue) and self._entries[
                    self._queue[pos]
                ].admitted_seq >= 0 and self._entries[
                    self._queue[pos]
                ].admitted_seq < victim.admitted_seq:
                    pos += 1
                self._queue.insert(pos, victim.req.request_id)
                preempted.append(victim.req.request_id)
                self.stats.preemptions += 1
            entry.generated += 1
            budget -= 1
            self.stats.kv_peak = max(self.stats.kv_peak, self._kv_tokens())
            decoded.append(entry.req.request_id)
            self.stats.decode_tokens += 1
            if entry.first_token_step < 0:
                entry.first_token_step = step
            if entry.generated >= entry.req.max_new_tokens:
                entry.state = _State.FINISHED
                entry.finish_step = step
                finished.append(entry.req.request_id)
                self.stats.finished += 1

        # (2) Chunked prefill of already-admitted requests, oldest first.
        for entry in sorted(
            (e for e in self._active() if e.state is _State.PREFILL),
            key=lambda e: e.admitted_seq,
        ):
            if budget <= 0:
                break
            need = entry.req.prompt_tokens + entry.generated - entry.prefilled
            take = min(need, budget)
            entry.prefilled += take
            budget -= take
            prefill_done += take
            if entry.prefilled >= entry.req.prompt_tokens + entry.generated:
                entry.state = _State.RUNNING

        # (3) Admit WAITING in strict FCFS while slots + KV allow, then
        # spend leftover budget on their prefill in the same step.
        while self._queue and budget > 0:
            head = self._entries[self._queue[0]]
            if len(self._active()) >= self.max_batch_seqs:
                break
            head_kv = head.req.prompt_tokens + head.generated
            if self._kv_tokens() + head_kv > self.max_kv_tokens:
                break  # strict FCFS: no skipping (starvation-free)
            self._queue.pop(0)
            head.state = _State.PREFILL
            head.prefilled = 0
            head.admitted_seq = self._admit_counter
            self._admit_counter += 1
            admitted.append(head.req.request_id)
            take = min(head_kv, budget)
            head.prefilled += take
            budget -= take
            prefill_done += take
            if head.prefilled >= head_kv:
                head.state = _State.RUNNING

        self.stats.prefill_tokens += prefill_done
        kv = self._kv_tokens()
        assert kv <= self.max_kv_tokens, "KV budget invariant violated"
        self.stats.kv_peak = max(self.stats.kv_peak, kv)
        return StepReport(
            step=step,
            decoded_ids=tuple(decoded),
            prefill_tokens=prefill_done,
            admitted_ids=tuple(admitted),
            preempted_ids=tuple(preempted),
            finished_ids=tuple(finished),
            kv_tokens=kv,
            running=sum(
                1 for e in self._active() if e.state is _State.RUNNING
            ),
        )

    def run(self, max_steps: int = 1_000_000) -> SchedulerStats:
        while not self.done:
            if self.stats.steps >= max_steps:
                raise RuntimeError(f"exceeded max_steps={max_steps}")
            self.step()
        return self.stats
