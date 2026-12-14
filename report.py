"""统一统计与离线输出。仅解码基础类型，禁止 pickle 导入对象。"""
import base64
from collections import Counter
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


def redact(value):
    text = re.sub(r'(?i)(bearer\s+|(?:api[_-]?key|authorization|token|password)["\x27: =]+)[^\s,}"\x27]+',r'\1***',str(value))
    return re.sub(r'sk-[\w-]+','***',text)[:360]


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
    info = json.loads(warm.read_text()) if warm.exists() else {}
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
                    msg = redact(msgs or r.get("error") or "无响应详情")
                    match = re.search(r'\b[45]\d\d\b|timeout|disconnect|connection|interrupt',msg,re.I)
                    errors.append(dict(bucket=point["bucket"],p=point["parallel"],time=r["start_time"],
                                       request_id=redact(r.get("request_id")),kind=match[0] if match else "其他",error=msg))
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
    return dict(state=state,exit_code=code,metrics=m,errors=errors,
                warmup=dict(bucket=point["bucket"],parallel=point["parallel"],planned=point["warmup"],**info))

def matrix(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    return [keys] + [[row.get(k) for k in keys] for row in rows] if keys else [["无记录"]]


def write_reports(root,data):
    cfg = data["config"]
    opt = cfg["report"]
    results = data["results"]
    (root/"metrics.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    metrics = [x["metrics"] for x in results]
    errors = [e for r in results for e in r["errors"]]
    sheets = {"测试配置":[["参数","值"],["run",data["run"]],["EvalScope",data["evalscope"]]]+
              [[f"{s}.{k}",str(v)] for s,d in cfg.items() for k,v in d.items()],
              "执行计划":matrix(data["plan"]), "性能指标":matrix(metrics)}
    if opt["include_warmup"]:
        sheets["预热记录"] = matrix([r["warmup"] for r in results])
    sheets["失败汇总"] = [["类型","次数"]]+[list(x) for x in Counter(e["kind"] for e in errors).items()]
    if opt["include_failure_details"]:
        sheets["失败明细"] = matrix(errors)
    if opt["excel"]:
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill, Font
        from openpyxl.utils import get_column_letter
        wb = Workbook()
        wb.properties.title = "KunlunPulse · 大模型性能测试报告"
        wb.remove(wb.active)
        for title, rows in sheets.items():
            ws = wb.create_sheet(title)
            for index,row in enumerate(rows,1):
                ws.append([re.sub(r'[\x00-\x1f]'," ",x) if isinstance(x,str) else x for x in row])
                for cell in ws[index]:
                    if cell.data_type=="f":
                        cell.data_type="s"
                    if isinstance(cell.value,float):
                        cell.number_format="0.000000"
            for c in ws[1]:
                c.fill=PatternFill("solid",fgColor="173852")
                c.font=Font(bold=True,color="FFFFFF")
                ws.column_dimensions[get_column_letter(c.column)].width=max(16,len(str(c.value))+5)
            if title=="测试配置":
                ws.column_dimensions["A"].width=36
                ws.column_dimensions["B"].width=64
            ws.freeze_panes="B2"
            ws.auto_filter.ref=ws.dimensions
        wb.save(root/"report.xlsx")
    if opt["html"]:
        def fmt(x):
            return "—" if x is None else f"{x:.6g}" if isinstance(x,float) else escape(str(x))
        tables=[]
        for title, rows in sheets.items():
            body="".join("<tr>"+"".join(f"<td>{fmt(v)}</td>" for v in row)+"</tr>" for row in rows)
            tables.append(f'<details {"open" if title not in ("测试配置","执行计划") else ""}><summary>{title}</summary>'
                          f'<div class="scroll"><table>{body}</table></div></details>')
        template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
        model=cfg["model"]
        label = f"{model['name']} · {model['protocol']} · {data['run']}"
        html = template.replace("@@DATA@@",json.dumps(metrics).replace("<",r"\u003c"))
        html = html.replace("@@TITLE@@",escape(label)).replace("@@TABLES@@","".join(tables))
        (root/"report.html").write_text(html,encoding="utf8")
    print("结果目录",root)
