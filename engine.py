"""每个测量点在独立进程执行，适配仅限此进程。"""
import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from importlib.metadata import version

sys.path.append(str(Path(__file__).resolve().parent / ".deps"))


class CaptureSession:
    """每次请求独立保存错误正文，避免并发请求之间串号。"""
    def __init__(self, session):
        self.session = session
        self.status = self.body = self.request_id = None

    @asynccontextmanager
    async def post(self, *args, **kwargs):
        async with self.session.post(*args, **kwargs) as response:
            self.status = response.status
            self.request_id = response.headers.get("X-Request-ID") or response.headers.get("Request-ID")
            yield response
            if response.status != 200:
                # EvalScope 已调用 json()/text()。复用 aiohttp 缓存，保留原文的空格和换行。
                try:
                    self.body = await response.text(errors="replace")
                except Exception:
                    pass  # 读取失败时仍保留 EvalScope 的错误信息


def capture_http(process_request):
    async def wrapped(self, client_session, url, headers, body):
        capture = CaptureSession(client_session)
        item = await process_request(self, capture, url, headers, body)
        if not item.success:
            item.status_code = capture.status or item.status_code
            item.request_id = item.request_id or capture.request_id
            if capture.body is not None:
                item.error = capture.body
        return item
    return wrapped


def install_hooks(folder, cap, wait, api_key=""):
    from evalscope.perf.core.strategies.multi_turn import MultiTurnStrategy
    from evalscope.perf.plugin.api.default_api import DefaultApiPlugin
    from evalscope.perf.plugin.datasets import utils
    from report import FAILURE_TAG, redact
    DefaultApiPlugin.process_request = capture_http(DefaultApiPlugin.process_request)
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
        started = time.monotonic()
        old_cap, put = self.args.max_tokens, self.queue.put
        stats = dict(actual=0, success=0, failed=0, max_tokens=cap or old_cap)

        async def observe(item):
            if not item.success:
                # EvalScope 1.9.1 不将 status_code/error 写入 result 表。
                failure = dict(http_status=item.status_code, time=item.start_time,
                               request_id=redact(item.request_id, api_key),
                               error=redact(item.error, api_key))
                if item.is_warmup:
                    stats.setdefault("errors", []).append(failure)
                else:
                    item.response_messages.append({FAILURE_TAG: failure})
            if item.is_warmup:
                stats["actual"] += 1
                stats["success" if item.success else "failed"] += 1
            await put(item)

        try:
            self.queue.put = observe
            if is_warmup:
                self.args.max_tokens = cap or old_cap
            await original(self, budget, is_warmup, deadline)
        finally:
            self.args.max_tokens, self.queue.put = old_cap, put
            if is_warmup:
                stats["seconds"] = round(time.monotonic() - started, 4)
                (folder / "warmup.json").write_text(json.dumps(stats), encoding="utf8")
        if not is_warmup:
            return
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
    install_hooks(folder, spec["cap"], spec["wait"], spec["api_key"])
    from evalscope.perf.main import run_perf_benchmark
    args["api_key"] = spec.pop("api_key") or None
    run_perf_benchmark(args)


if __name__ == "__main__":
    main()
