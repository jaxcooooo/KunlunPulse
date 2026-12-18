"""统一统计与离线输出。仅解码基础类型，禁止 pickle 导入对象。"""
import base64
from collections import Counter
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from html import escape
import io
import json
import math
import pickle
import re
import sqlite3
from contextlib import closing
from statistics import fmean


# HTML 概览、并发趋势和 Excel 首页使用同一组指标与列序。
CORE_METRICS = (
    ("ttft_s_p50", "P50 TTFT(s)"),
    ("ttft_s_p95", "P95 TTFT(s)"),
    ("ttft_s_p90", "P90 TTFT(s)"),
    ("rate_p5", "P5 Rate(t/s)"),
    ("rate_p50", "P50 Rate(t/s)"),
    ("rate_p95", "P95 Rate(t/s)"),
    ("cache_pct", "Avg Cache Hit Ratio"),
)


def ordered_metrics(metrics, plan):
    # 仅重排展示行，保留原始结果和完整指标的执行顺序。
    order = {}
    for item in [*plan, *metrics]:
        order.setdefault(item["bucket"].upper(), len(order))
    return sorted(metrics, key=lambda m: (order[m["bucket"].upper()], int(m["parallel"])))


def core_table(metrics):
    rows = [["上下文", "并发"] + [label for _, label in CORE_METRICS]]
    for m in metrics:
        rows.append([m["bucket"].upper(), int(m["parallel"])] + [m.get(k) for k, _ in CORE_METRICS])
    return rows


def core_display(key, value):
    if value is None:
        return "—"
    precision = Decimal("0.0001" if key.startswith("ttft") else "0.01")
    rounded = Decimal(str(value)).quantize(precision, rounding=ROUND_HALF_UP)
    return f"{rounded:f}" + ("%" if key == "cache_pct" else "")


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("不支持对象")


def decode(raw):
    try:
        return Plain(io.BytesIO(base64.b64decode(raw))).load()
    except Exception:
        return None


def cached(messages):
    for m in reversed(messages if isinstance(messages,list) else [messages]):
        if not isinstance(m,dict):
            continue
        message = m.get("message")
        u = m.get("usage") or (message.get("usage") if isinstance(message,dict) else None)
        if not isinstance(u,dict):
            continue
        v = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        if v is None:
            v = u.get("prompt_cache_hit_tokens",u.get("cache_read_input_tokens"))
        if isinstance(v,(float,int)):
            return v
    return None


FAILURE_TAG = "__kunlunpulse_failure__"


def redact(value, api_key=""):
    if value is None:
        return None
    text = str(value)
    if api_key:
        text = text.replace(api_key, "***")
    text = re.sub(r'(?i)(\bbearer\s+)[^\s,}"\x27]+', r'\1***', text)
    text = re.sub(r'(?i)(\b(?:api[_-]?key|authorization|token|access_token|password)["\x27]?\s*[:=]\s*["\x27]?)(?:bearer\s+)?[^\s,}"\x27]+',
                  r'\1***', text)
    return re.sub(r'\bsk-[\w-]+', '***', text)


def failure_record(point, phase, detail):
    status = detail.get("http_status")
    msg = detail.get("error")
    request_id = detail.get("request_id")
    if not request_id and isinstance(msg, str) and msg.lstrip().startswith("{"):
        try:
            payload = json.loads(msg)
            request_id = payload.get("request_id") or payload.get("requestId")
        except ValueError:
            pass
    match = re.search(r'\b[45]\d\d\b|timeout|disconnect|connection|interrupt', msg or "", re.I)
    kind = f"HTTP {status}" if status else (match[0] if match else "其他")
    return dict(bucket=point["bucket"], p=point["parallel"], phase=phase, time=detail.get("time"),
                request_id=redact(request_id), http_status=status, kind=kind,
                error=msg if msg is not None else "无响应详情")


def distribution(out, name, values):
    vals = sorted(values)
    out[name+"_n"] = len(vals)
    if not vals:
        return
    out.update({name+"_avg":fmean(vals),name+"_min":vals[0],name+"_max":vals[-1]})
    for p in (5,50,90,95,99):
        k = (len(vals)-1)*p/100
        a = int(k)
        out[f"{name}_p{p}"] = vals[a]+(vals[math.ceil(k)]-vals[a])*(k-a)


def collect(folder, point, code, compact=None):
    warm = folder/"warmup.json"
    info = json.loads(warm.read_text(encoding="utf8")) if warm.exists() else {}
    warm_errors = [failure_record(point, "预热", e) for e in info.pop("errors", [])]
    errors, rows, intervals = [], [], []
    db = next(folder.rglob("benchmark_data.db"),None)
    if db:
        with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            for row in conn.execute("SELECT * FROM result"):
                r = dict(row)
                r.pop("request",None)
                msgs = decode(r.pop("response_messages",None))
                r["cached"] = cached(msgs)
                itl = r.pop("inter_token_latencies",None)
                if r["success"]:
                    if itl:
                        intervals.extend(x for x in (json.loads(itl) or []) if isinstance(x,(int,float)))
                else:
                    last = msgs[-1] if isinstance(msgs, list) and msgs else None
                    detail = last.get(FAILURE_TAG) if isinstance(last, dict) else None
                    if not isinstance(detail, dict):
                        # 兼容没有额外诊断记录的历史数据库。
                        detail = dict(http_status=r.get("status_code"), time=r["start_time"],
                                      request_id=r.get("request_id"), error=redact(r.get("error") or msgs or None))
                    error = failure_record(point, "正式", detail)
                    errors.append(error)
                    r.update(http_status=error["http_status"], error=error["error"], request_id=error["request_id"])
                rows.append(r)
    if compact:
        (compact/f"{point['bucket']}_p{point['parallel']}.jsonl").write_text(
            "".join(json.dumps(r,default=str)+"\n" for r in rows),encoding="utf8")
    ok = [r for r in rows if r["success"]]
    n = len(rows)
    m = dict(bucket=point["bucket"],parallel=point["parallel"],planned=point["total"],requests=n,
             success=len(ok),failed=n-len(ok),success_pct=100*len(ok)/n if n else None)
    for key,label in [("first_chunk_latency","ttft_s"),("latency","ttlt_s"),("time_per_output_token","tpot_s")]:
        distribution(m,label,[r[key] for r in ok if r.get(key) is not None])
    distribution(m,"itl_s",intervals)
    rates = []
    for r in ok:
        t = (r["latency"] or 0)-(r["first_chunk_latency"] or 0)
        if t>=.1 and (r["completion_tokens"] or 0)>=5:
            rates.append(r["completion_tokens"]/t)
    distribution(m,"rate",rates)
    if ok:
        wall = max(r["completed_time"] for r in ok)-min(r["start_time"] for r in ok)
        m["duration_s"] = wall
        if wall>0:
            m["rps"] = len(ok)/wall
        for key,label in [("prompt_tokens","input"),("completion_tokens","output")]:
            vals = [r[key] for r in ok if r[key] is not None]
            if len(vals)==len(ok):
                m[label+"_avg"] = fmean(vals)
                m[label+"_tokens"] = sum(vals)
                if wall>0:
                    m[label+"_tps"] = sum(vals)/wall
                    m[label+"_tpm"] = sum(vals)*60/wall
        for field in ("tokens","tpm"):
            if "input_"+field in m and "output_"+field in m:
                m["total_"+field] = m["input_"+field]+m["output_"+field]
        valid = [r for r in ok if r["cached"] is not None and r["prompt_tokens"]]
        m["cache_samples"] = len(valid)
        if valid:
            m["cache_source"] = "usage"
            m["cached_avg"] = fmean(r["cached"] for r in valid)
            m["cache_pct"] = 100*sum(r["cached"] for r in valid)/sum(r["prompt_tokens"] for r in valid)
        elif db.with_name("benchmark_summary.json").exists():
            native = json.loads(db.with_name("benchmark_summary.json").read_text(encoding="utf8"))
            # 单轮模式下 EvalScope 可能将缺失的缓存数据估算成零。
            value = native.get("KV Cache Hit Rate (%)")
            if isinstance(value,(float,int)) and 0 < value <= 100:
                m.update(cache_source="EvalScope",cache_pct=value)
    state = "执行异常" if code else "记录不完整" if n!=point["total"] or info.get("actual",0)!=point["warmup"] else "完成"
    m["state"] = state
    return dict(state=state,exit_code=code,metrics=m,errors=errors,warmup_errors=warm_errors,
                warmup=dict(bucket=point["bucket"],parallel=point["parallel"],planned=point["warmup"],**info))

def matrix(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    return [keys] + [[row.get(k) for k in keys] for row in rows] if keys else [["无记录"]]


def failure_tables(errors):
    summary = Counter((e.get("phase", "正式"), e["kind"]) for e in errors)
    counts = [["阶段", "类型", "次数"]] + [[phase, kind, n] for (phase, kind), n in summary.items()]
    details = [["上下文", "并发", "阶段", "HTTP 状态码", "请求 ID", "开始时间", "类型", "服务端错误原文 / 异常信息"]]
    for e in errors:
        msg = e.get("error")
        details.append([e.get("bucket"), e.get("p"), e.get("phase", "正式"), e.get("http_status"),
                        e.get("request_id"), e.get("time"), e["kind"], "（空响应体）" if msg == "" else msg])
    return counts, details


def report_stem(model_name):
    """模型标识可能带有供应商前缀或版本分隔符，仅用于文件名时替换。"""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(model_name or "").strip())
    # 为扩展名留出空间，兼容 Linux 的文件名长度限制和 Windows 保留名。
    name = name.encode("utf8")[:248].decode("utf8", errors="ignore").rstrip(" .")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name.partition(".")[0].rstrip(), re.I):
        name = "_" + name
    return name or "report"


def write_reports(root, data):
    cfg = data["config"]
    opt = cfg["report"]
    results = data["results"]
    # 正常配置已剥离密钥，离线导入旧配置时也不输出明文。
    if "api_key" in cfg["model"]:
        model = {k: v for k, v in cfg["model"].items() if k != "api_key"}
        cfg = dict(cfg, model=model)
        data = dict(data, config=cfg)
    (root/"metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    metrics = [x["metrics"] for x in results]
    ordered = ordered_metrics(metrics, data["plan"])
    errors = [e for r in results for e in r["errors"]]
    sheets = {
        "核心指标": core_table(ordered),
        "测试配置": [["参数", "值"], ["run", data["run"]], ["EvalScope", data["evalscope"]]]
                    + [[f"{s}.{k}", str(v)] for s, d in cfg.items() for k, v in d.items()],
        "执行计划": matrix(data["plan"]),
        "性能指标": matrix(metrics),
    }
    if opt["include_warmup"]:
        sheets["预热记录"] = matrix([r["warmup"] for r in results])
        errors.extend(e for r in results for e in r.get("warmup_errors", []))
    sheets["失败汇总"], details = failure_tables(errors)
    if opt["include_failure_details"]:
        sheets["失败明细"] = details
    stem = report_stem(cfg["model"].get("name"))
    if opt["excel"]:
        write_excel(root / f"{stem}.xlsx", sheets)
    if opt["html"]:
        write_html(root / f"{stem}.html", data, sheets, ordered)
    print("结果目录", root)


def write_excel(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, PatternFill, Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.properties.title = "KunlunPulse · 大模型性能测试报告"
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        if title == "失败明细":
            # Excel 每个单元格最多 32767 字符。长正文拆列，保留一条请求一行。
            parts = [row[:-1] + [row[-1][i:i+16000] for i in range(0, len(row[-1]), 16000)]
                     if isinstance(row[-1], str) else row for row in rows[1:]]
            extra = max((len(r) - len(rows[0]) for r in parts), default=0)
            rows = [rows[0] + [f"错误原文续 {i+1}" for i in range(extra)], *parts]
        for index, row in enumerate(rows, 1):
            ws.append([re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', " ", x) if isinstance(x, str) else x for x in row])
            for cell in ws[index]:
                if cell.data_type in ("f", "e"):
                    cell.data_type = "s"
                if title == "失败明细" and cell.column >= 8:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000"
        for c in ws[1]:
            c.fill = PatternFill("solid", fgColor="173852")
            c.font = Font(bold=True, color="FFFFFF")
            ws.column_dimensions[get_column_letter(c.column)].width = max(16, len(str(c.value)) + 5)
        if title == "测试配置":
            ws.column_dimensions["A"].width = 36
            ws.column_dimensions["B"].width = 64
        if title == "失败明细":
            ws.column_dimensions["E"].width = 40
            for col in range(8, ws.max_column + 1):
                ws.column_dimensions[get_column_letter(col)].width = 88
        ws.freeze_panes = "C2" if title == "核心指标" else "B2"
        if title == "核心指标":
            for col, (key, _) in enumerate(CORE_METRICS, 3):
                if key.startswith("ttft"):
                    color, fmt = "16665E", "0.0000"
                elif key.startswith("rate"):
                    color, fmt = "29558B", "0.00"
                else:
                    color, fmt = "875517", "0.00%"
                ws.cell(1, col).fill = PatternFill("solid", fgColor=color)
                for idx in range(2, len(rows) + 1):
                    cell = ws.cell(idx, col)
                    if cell.value is None:
                        cell.value = "—"
                    else:
                        # 只有 Excel 核心页使用 0–1 的百分比数值。
                        if key == "cache_pct":
                            cell.value = float(Decimal(str(cell.value)) / 100)
                        cell.number_format = fmt
        ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def report_info(data):
    cfg = data["config"]
    perf = cfg.get("perf", {})
    points = data["plan"] or [r["metrics"] for r in data["results"]]
    buckets = " / ".join(dict.fromkeys(p["bucket"].upper() for p in points))
    levels = ", ".join(map(str, sorted({int(p["parallel"]) for p in points})))
    info = [("协议", cfg["model"].get("protocol"))]
    # run.py 在创建结果目录时用本地时间生成 Run ID。
    try:
        started = datetime.strptime(str(data["run"]), "%Y%m%d_%H%M%S_%f")
    except ValueError:
        pass
    else:
        info.append(("测试时间", started.strftime("%Y-%m-%d %H:%M:%S")))
    info.extend([("Run ID", data["run"]), ("EvalScope", data["evalscope"]),
                 ("计划上下文" if data["plan"] else "上下文", buckets or None),
                 ("并发", levels or None), ("最大输出 Token", perf.get("max_tokens")),
                 ("流式输出", {True: "开启", False: "关闭"}.get(perf.get("stream")))])
    return info


def write_html(path, data, sheets, metrics):
    def fmt(value):
        return "—" if value is None else escape(str(value))

    def pairs(items):
        return "".join(f"<div><dt>{key}</dt><dd>{fmt(v)}</dd></div>" for key, v in items)

    def tr(values):
        return "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in values) + "</tr>"

    requests, success, failed = (sum(m[k] for m in metrics) for k in ("requests", "success", "failed"))
    overview = [("测试组数", len(metrics)), ("正式请求", requests), ("成功请求", success),
                ("失败请求", failed), ("请求成功率", f"{100 * success / requests:.2f}%" if requests else None)]
    header, *values = sheets["核心指标"]
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in header)
    body = "".join(tr(row[:2] + [core_display(key, v) for (key, _), v in zip(CORE_METRICS, row[2:])])
                   for row in values)

    tables = []
    for title in ("性能指标", "测试配置", "执行计划", "预热记录", "失败汇总", "失败明细"):
        if title not in sheets:
            continue
        label = "完整性能指标" if title == "性能指标" else title
        opened = " open" if (failed or len(sheets["失败汇总"]) > 1) and title.startswith("失败") else ""
        search = ('<label>筛选失败明细 <input type="search" id="search" placeholder="档位、状态码或请求 ID"></label>'
                  if title == "失败明细" else "")
        rows = "".join(tr(row) for row in sheets[title])
        tables.append(f'<details{opened}><summary>{label}</summary>{search}'
                      f'<div class="scroll"><table>{rows}</table></div></details>')

    context = {
        "MODEL": fmt(data["config"]["model"].get("name")),
        "INFO": pairs(report_info(data)), "OVERVIEW": pairs(overview),
        "CORE_HEAD": head, "CORE_BODY": body,
        "DATA": json.dumps(metrics).replace("<", r"\u003c"),
        "CORE_METRICS": json.dumps(CORE_METRICS),
        "TABLES": "".join(tables),
    }
    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    html = re.sub(r"@@([A-Z_]+)@@", lambda m: context[m[1]], template)
    path.write_text(html, encoding="utf8")
