"""仅访问本机临时服务，验证真实 EvalScope 阶段切换。"""
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
calls = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        calls.append(req['max_tokens'])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for i in range(2):
            chunk = dict(id="mock", object="chat.completion.chunk", model="mock",
                         choices=[dict(index=0, delta=dict(content="hello"), finish_reason="stop" if i else None)])
            if i:
                chunk["usage"] = dict(prompt_tokens=128000, completion_tokens=10, total_tokens=128010,
                                      prompt_tokens_details=dict(cached_tokens=38400))
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        from run import execute
        from settings import load_config
        cfg, _ = load_config(ROOT/"config.yaml")
        cfg["model"].update(name="mock",api_key_env="",protocol="openai",
                            url=f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
        cfg["perf"].update(max_tokens=16,stream=True)
        cfg["warmup"].update(max_tokens=1,after_wait_seconds=0)
        point = dict(bucket="128k",parallel=2,warmup=2,total=3,tokenizer=str(Path(sys.argv[1]).resolve()))
        assert execute(Path(tmp),cfg,point)==0
        print(calls)
        assert calls == [1,1,16,16,16]
        assert json.loads((Path(tmp)/"warmup.json").read_text())["success"] == 2
        from report import collect, write_reports
        from openpyxl import load_workbook
        result = collect(Path(tmp),point,0)
        assert result["metrics"]["success"] == 3
        assert result["metrics"]["requests"] == 3
        assert result["metrics"].get("cache_pct") == 30
        write_reports(Path(tmp), dict(run="mock",config=cfg,plan=[point],results=[result],evalscope="1.9.1"))
        assert load_workbook(Path(tmp)/"report.xlsx")["性能指标"].max_row == 2
        assert "ttft_s" in (Path(tmp)/"report.html").read_text()
        print("PASS: warmup, formal, cache, HTML, XLSX")
