"""每个测量点在独立进程执行，适配仅限此进程。"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from importlib.metadata import version

sys.path.append(str(Path(__file__).resolve().parent / ".deps"))


def install_hooks(folder, cap, wait):
    from evalscope.perf.core.strategies.multi_turn import MultiTurnStrategy
    from evalscope.perf.plugin.datasets import utils
    original = MultiTurnStrategy._run_phase
    tokenize = utils.tokenize_chat_messages

    def normalized(tokenizer, messages, add_generation_prompt=True):
        result = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt)
        ids = getattr(result, "input_ids", result)
        if isinstance(ids, dict):
            ids = ids.get("input_ids")
        if ids is None:
            return tokenize(tokenizer, messages, add_generation_prompt)
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return ids[0] if ids and isinstance(ids[0], list) else ids

    utils.tokenize_chat_messages = normalized

    async def phase(self, budget, is_warmup, deadline=None):
        if not is_warmup:
            return await original(self, budget, False, deadline)
        started = time.monotonic()
        old_cap, put = self.args.max_tokens, self.queue.put
        stats = dict(actual=0, success=0, failed=0, max_tokens=cap or old_cap)

        async def observe(item):
            if item.is_warmup:
                stats["actual"] += 1
                stats["success" if item.success else "failed"] += 1
            await put(item)

        try:
            self.queue.put = observe
            self.args.max_tokens = cap or old_cap
            await original(self, budget, True, deadline)
        finally:
            self.args.max_tokens, self.queue.put = old_cap, put
            stats["seconds"] = round(time.monotonic() - started, 4)
            (folder / "warmup.json").write_text(json.dumps(stats), encoding="utf8")
        if stats["actual"] != budget:
            raise RuntimeError("预热阶段请求记录不完整")
        await asyncio.sleep(wait)

    MultiTurnStrategy._run_phase = phase


def main():
    spec = json.load(sys.stdin)
    args = spec["args"]
    folder = Path(args["outputs_dir"])
    if version("evalscope") != "1.9.1":
        raise RuntimeError("需要 EvalScope 1.9.1")
    install_hooks(folder, spec["cap"], spec["wait"])
    from evalscope.perf.main import run_perf_benchmark
    args["api_key"] = spec.pop("api_key") or None
    run_perf_benchmark(args)


if __name__ == "__main__":
    main()
