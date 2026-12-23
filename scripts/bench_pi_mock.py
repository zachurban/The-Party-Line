"""Run from a development checkout with PYTHONPATH pointing at the tree to measure."""

import asyncio
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

from cellmate.memory import Memory
from cellmate_pi.config import load
from cellmate_pi.personas import Directory

sys.path.insert(0, str(Path.cwd() / "tests"))
from pytest import MonkeyPatch
from test_pi import make_call


async def main():
    cfg = load()
    with tempfile.TemporaryDirectory() as tmp, MonkeyPatch.context() as patch:
        memory = Memory(Path(tmp), "off")
        directory = Directory(cfg)
        elapsed = []
        cpu = time.process_time()
        for _ in range(200):
            start = time.perf_counter()
            call, _ = make_call(cfg, memory, patch, persona=directory.persona(1, memory))
            await call.connect()
            task = asyncio.create_task(call.run())
            async with asyncio.timeout(2):
                while not call.audio.player.busy:
                    await asyncio.sleep(0)
            elapsed.append(1000 * (time.perf_counter() - start))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await call.finish(save=False)
        print(
            "CPU ms/call, median ms to queued mock audio, process peak KiB",
            round((time.process_time() - cpu) * 5, 3),
            round(statistics.median(elapsed), 3),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )


if __name__ == "__main__":
    asyncio.run(main())
