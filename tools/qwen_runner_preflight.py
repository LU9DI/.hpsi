#!/usr/bin/env python3
"""Dry-run/preflight CLI for the Qwen2.5-7B shard-a-shard runner.

Reads a plan JSON (or prints the unverified default template with
``--template``), evaluates it fail-closed, and prints the verdict as
JSON.  It downloads nothing, executes no model, creates no account,
and writes no files.  Exit 0 only for READY_DRY_RUN, 2 for BLOCKED.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi.qwen_runner_preflight import (  # noqa: E402
    READY_DRY_RUN,
    default_plan,
    evaluate_preflight,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", nargs="?", help="plan JSON file")
    parser.add_argument("--template", action="store_true",
                        help="print the unverified default plan and exit")
    parser.add_argument("--mode", choices=("local", "kaggle"),
                        default="local", help="template mode")
    args = parser.parse_args(argv)

    if args.template:
        # Template e BLOCKED por desenho (nada verificado): imprimir
        # o plano nao e aprovacao. Exit 2, como qualquer BLOCKED,
        # para script nao confundir template com READY_DRY_RUN.
        print(json.dumps(default_plan(args.mode), indent=2, sort_keys=True))
        return 2
    if not args.plan:
        parser.error("a plan JSON file is required (or --template)")
    try:
        plan = json.loads(Path(args.plan).read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(json.dumps({"state": "BLOCKED",
                          "reasons": [f"unreadable plan: {exc}"],
                          "downloaded_bytes": 0, "executed": False,
                          "final_go": "BLOCKED"}, indent=2))
        return 2
    verdict = evaluate_preflight(plan)
    print(json.dumps(dataclasses.asdict(verdict), indent=2, sort_keys=True))
    return 0 if verdict.state == READY_DRY_RUN else 2


if __name__ == "__main__":
    raise SystemExit(main())
