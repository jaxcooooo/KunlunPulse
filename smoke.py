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


def check_reports(folder, results):
    from openpyxl import load_workbook
    workbook = load_workbook(folder / "mock.xlsx")
    assert workbook["性能指标"].max_row == len(results) + 1
    sheet = workbook.active
    assert sheet.title == "核心指标" and sheet.freeze_panes == "C2"
    assert sheet.auto_filter.ref == sheet.dimensions
    html = (folder / "mock.html").read_text(encoding="utf8")
    labels = ["上下文", "并发", "P50 TTFT(s)", "P95 TTFT(s)", "P90 TTFT(s)", "P5 Rate(t/s)",
              "P50 Rate(t/s)", "P95 Rate(t/s)", "Avg Cache Hit Ratio"]
    assert [cell.value for cell in sheet[1]] == labels
    assert "".join(f'<th scope="col">{label}</th>' for label in labels) in html
    assert "@@" not in html
    workbook.close()
    return sheet, html


def report_only():
    """不依赖模型、分词器或 EvalScope 的本地报告回归检查。"""
    from report import report_stem, write_reports
    assert report_stem("deepseek-v4.1-flash") == "deepseek-v4.1-flash"
    assert report_stem("org/model:1") == "org_model_1"
    assert report_stem("CON") == "_CON"
    cfg = dict(model=dict(name="mock", protocol="openai"),
               report=dict(html=True, excel=True, include_warmup=False, include_failure_details=False))
    plan = [dict(bucket="200k", parallel=1), dict(bucket="128k", parallel=4)]
    results = [
        dict(metrics=dict(**plan[1], requests=1, success=0, failed=1),
             errors=[dict(kind="timeout")]),
        dict(metrics=dict(**plan[0], requests=3, success=3, failed=0, ttft_s_p50=0,
                          ttft_s_p95=3.5, ttft_s_p90=2, rate_p5=1, rate_p50=2, rate_p95=3,
                          cache_pct=98.445), errors=[]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_reports(folder, dict(run="mock", config=cfg, plan=plan, results=results, evalscope="1.9.1"))
        sheet, html = check_reports(folder, results)
        assert [c.value for c in sheet[2]] == ["200K", 1, 0, 3.5, 2, 1, 2, 3, 0.98445]
        assert [c.value for c in sheet[3][2:]] == ["—"] * 7
        assert all(v in html for v in ("75.00%", "0.0000", "98.45%"))
        assert 'id="search"' not in html and "预热记录" not in html
        from openpyxl import load_workbook
        from report import redact, failure_record
        from run import default_config
        assert default_config() == ROOT / "config.yaml"
        cfg["report"].update(include_warmup=True, include_failure_details=True)
        for r in results:
            r["warmup"] = {}
        body = '{"error":"<limit>","request_id":"test-429"}'
        results[0]["errors"] = [failure_record(plan[1], "正式", dict(http_status=429, error=body))]
        results[0]["warmup_errors"] = [failure_record(plan[1], "预热", dict(
            http_status=401, error=redact("Bearer secret-value " + "a"*400)))]
        write_reports(folder, dict(run="mock", config=cfg, plan=plan, results=results, evalscope="1.9.1"))
        html = (folder / "mock.html").read_text(encoding="utf8")
        assert "HTTP 429" in html and "&lt;limit&gt;" in html and "secret-value" not in html
        wb = load_workbook(folder / "mock.xlsx")
        details = wb["失败明细"]
        assert details["D2"].value == 429 and details["E2"].value == "test-429"
        assert details["H2"].value == body and details["C3"].value == "预热"
        assert details["D3"].value == 401 and details["H3"].value.endswith("a"*400)
        wb.close()
    print("PASS: offline reports")


if __name__ == '__main__' and sys.argv[1:] == ["--report-only"]:
    report_only()
elif __name__ == '__main__':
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
        result = collect(Path(tmp),point,0)
        assert result["metrics"]["success"] == 3
        assert result["metrics"]["requests"] == 3
        assert result["metrics"].get("cache_pct") == 30
        write_reports(Path(tmp), dict(run="mock",config=cfg,plan=[point],results=[result],evalscope="1.9.1"))
        sheet, html = check_reports(Path(tmp), [result])
        assert sheet["I2"].value == 0.3 and sheet["I2"].number_format == "0.00%"
        assert "30.00%" in html and "ttft_s" in html
        print("PASS: warmup, formal, cache, HTML, XLSX")
