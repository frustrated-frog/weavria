"""比较同一任务在连续执行和 SQLite 进程恢复后的交付。"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.admitted_read_recovery import crash_child, interrupt, offline_finish, run_arm
from examples.live_memory_formation import Transport
from examples.m1_harness import load_dataset, load_environment
from weavria.models import OpenAICompatibleSessionProvider


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crash-child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--pairs", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.crash_child:
        await crash_child(args.crash_child, args.batch)
        return
    transport = None
    model = load_dataset().model
    if args.live:
        load_environment(args.env_file)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != model.name:
            raise ValueError("expected frozen M1 provider")
        transport = Transport(
            base, os.environ["WEAVRIA_MODEL_API_KEY"], load_dataset().budgets.model_seconds
        )
    try:
        with TemporaryDirectory() as tmp:
            for pair in range(1, args.pairs + 1):
                for resume in (False, True) if pair % 2 == 1 else (True, False):
                    arm = "resumed" if resume else "continuous"
                    path = Path(tmp) / f"{pair}-{arm}.db"
                    if resume:
                        await interrupt(path, args.batch)
                    offset = transport.calls if transport else 0
                    continuation = (
                        OpenAICompatibleSessionProvider(
                            model.provider_config(), transport=transport
                        )
                        if transport
                        else offline_finish()
                    )
                    outcome = await run_arm(
                        path, continuation, resume_after=args.batch if resume else None
                    )
                    print(
                        json.dumps(
                            {
                                "pair": pair,
                                "arm": arm,
                                **outcome.model_dump(),
                                "provider": transport.observations[offset:] if transport else [],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
    finally:
        if transport is not None:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
