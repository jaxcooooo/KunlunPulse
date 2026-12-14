"""KunlunPulse. Windows 默认委托本机 WSL；Linux 直接使用当前 Python。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / ".deps"))


def load_runtime_paths():
    # Windows 启动 WSL 前只需要标准库。仅加载本机路径，不读取密钥。
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("PERF_WSL_PYTHON", "PERF_TOKENIZERS") and value.strip():
                os.environ.setdefault(key.strip(), value.strip())


def default_config():
    local = ROOT / "bench.local.yaml"
    return local if local.exists() else ROOT / "config.yaml"


def launch_wsl():
    python = os.getenv("PERF_WSL_PYTHON", "python3")
    env = os.environ.copy()
    env["WSLENV"] = ":".join(filter(None,[env.get("WSLENV"),"MODEL_API_KEY/u"]))
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        flag, sep, value = arg.partition("=")
        if flag not in ("--config", "--input"):
            continue
        j = i if sep else i + 1
        if j >= len(args):
            continue
        path = Path(value if sep else args[j])
        if path.is_absolute() and path.drive:
            converted = subprocess.check_output(
                ["wsl.exe", "--", "wslpath", "-u", path.as_posix()], text=True).strip()
        else:
            converted = path.as_posix()
        args[j] = (flag + "=" if sep else "") + converted
    return subprocess.call(["wsl.exe","--",python,"run.py",*args],cwd=ROOT,env=env)


def prepare_tokenizer(value, tmp):
    # 本机 GLM 分词器缺少对话模板时，在本组临时目录补齐，保留共享文件原样。
    source = Path(value)
    template = ROOT / "glm46.jinja"
    if (source.name.lower() != "glm-4.6" or not source.is_dir()
            or (source / "chat_template.jinja").exists() or not template.is_file()):
        return value
    target = Path(tmp) / source.name
    target.mkdir()
    for file in source.iterdir():
        if file.is_file():
            (target / file.name).symlink_to(file.resolve())
    (target / "chat_template.jinja").symlink_to(template)
    return str(target)


def execute(folder, cfg, point, api_key=""):
    from matrix import BANDS
    model, perf, warm = cfg["model"], cfg["perf"], cfg["warmup"]
    bucket = point["bucket"]
    _, low, high, _ = BANDS[bucket]
    temp = perf["temperature"]
    if temp is None:
        temp = 1.0 if any(t in model["name"].lower() for t in ("kimi","moonshot")) else 0.0
    args = dict(model=model["name"], api=model["protocol"], url=model["url"],
                tokenizer_path=point["tokenizer"], temperature=temp, headers={"Accept-Encoding":"identity"},
                parallel=[point["parallel"]], number=[point["total"]], dataset="custom_multi_turn",
                dataset_path=str(ROOT/f"datasets/kunlunpulse_zh_{bucket}.jsonl"),
                min_prompt_length=low,max_prompt_length=high, multi_turn=True,max_turns=1,
                warmup_num=point["warmup"], db_commit_interval=5, outputs_dir=str(folder),
                no_timestamp=True,no_test_connection=True)
    for k in ("max_tokens","stream","connect_timeout","read_timeout"):
        args[k] = perf[k]
    spec = dict(args=args, api_key=api_key,cap=warm["max_tokens"],wait=warm["after_wait_seconds"])
    return subprocess.run([sys.executable,str(ROOT/"engine.py")],input=json.dumps(spec),text=True,
                          cwd=folder).returncode


def main():
    from settings import load_config
    from matrix import plan
    from report import write_reports, collect
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=["bench","report"],default="bench")
    parser.add_argument("--config", type=Path, help="指定配置文件，默认优先使用 bench.local.yaml，其次 config.yaml")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--profile",choices=["custom","standard"])
    parser.add_argument("--bucket", help="输入档位，可选 128k、200k，多个档位用英文逗号分隔")
    parser.add_argument("--concurrency")
    parser.add_argument("--total",type=int,help="每组正式请求次数，省略时默认按并发匹配")
    parser.add_argument("--warmup",type=int,help="每组额外预热次数，0 关闭")
    parser.add_argument("--warmup-max-tokens",type=int)
    parser.add_argument("--dry-run",action="store_true")
    cli = parser.parse_args()
    if cli.action == "report":
        if not cli.input:
            parser.error("请指定 --input 结果目录")
        write_reports(cli.input, json.loads((cli.input/"metrics.json").read_text(encoding="utf8")))
        return 0
    config = cli.config or default_config()
    print(f"使用配置文件 {config.name}", flush=True)
    try:
        cfg, api_key = load_config(config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if cli.warmup_max_tokens is not None:
        cfg["warmup"]["max_tokens"] = cli.warmup_max_tokens
    model, ex, report = cfg["model"],cfg["execution"],cfg["report"]
    retention = report["retention"]
    if retention not in ("full","compact","report_only"):
        parser.error("retention 配置错误")
    try:
        points = list(plan(cfg,cli))
    except ValueError as exc:
        parser.error(str(exc))
    if cli.profile:
        cfg["perf"]["mode"] = cli.profile
    if cli.warmup is not None:
        cfg["warmup"].update(enabled=cli.warmup>0,mode="fixed",number=cli.warmup,number_by_bucket={})
    if cli.total is not None:
        cfg["perf"].update(total=cli.total,total_by_concurrency={})
    cfg["perf"]["buckets"] = list(dict.fromkeys(p["bucket"] for p in points))
    cfg["perf"]["concurrency"] = sorted({p["parallel"] for p in points})
    if not points:
        parser.error("没有可执行的压测组")
    for pt in points:
        print("{bucket:5} p={parallel:3} warmup={warmup:4} formal={total:5}".format(**pt))
    if not cli.dry_run:
        for bucket in cfg["perf"]["buckets"]:
            dataset = ROOT / "datasets" / f"kunlunpulse_zh_{bucket}.jsonl"
            if not dataset.is_file() or not dataset.stat().st_size:
                parser.error(f"请按 SOURCE.md 准备数据集 {dataset.name}")
            with dataset.open("rb") as f:
                if f.read(7)==b"version":
                    parser.error("数据集是 LFS 指针，请先获取实际文件")
    n, w = sum(p["total"] for p in points), sum(p["warmup"] for p in points)
    print(f"组数 {len(points)} | 预热 {w} | 正式 {n} | 总计 {n+w}",flush=True)
    if cli.dry_run:
        return 0
    url = urlsplit(model["url"])
    if url.scheme not in ("http","https") or not url.hostname or url.username or url.query or url.fragment:
        parser.error("请配置不含凭据和查询参数的完整模型 URL")
    if model["api_key_env"] and not api_key:
        parser.error("请填写 model.api_key 或设置环境变量 " + model["api_key_env"])
    root = ROOT/"results"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    print(root,flush=True)
    data = dict(project="KunlunPulse",config=cfg,plan=points,results=[],evalscope="1.9.1",run=root.name)
    (root/"config.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    try:
        for i, pt in enumerate(points):
            if i:
                key = "bucket_cooldown" if points[i-1]["bucket"]!=pt["bucket"] else "concurrency_cooldown"
                time.sleep(ex[key])
            name = f"{pt['bucket']}_p{pt['parallel']}"
            print(f"[{i+1}/{len(points)}] {name}",flush=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = root/"raw"/name if retention=="full" else Path(tmp)
                folder.mkdir(parents=True,exist_ok=True)
                tokenizer = prepare_tokenizer(pt["tokenizer"], tmp)
                code = execute(folder, cfg, dict(pt, tokenizer=tokenizer), api_key)
                result = collect(folder,pt,code,root if retention=="compact" else None)
                if api_key:
                    for error in result["errors"]:
                        for key in ("error", "request_id"):
                            error[key] = error[key].replace(api_key, "***")
                data["results"].append(result)
                (root/"metrics.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
            print(name,result["state"],result["metrics"]["requests"],flush=True)
            if result["state"]!="完成" and not ex["continue_on_error"]:
                break
    finally:
        write_reports(root,data)
    return int(len(data["results"])!=len(points) or any(r["state"]!="完成" for r in data["results"]))


if __name__ == "__main__":
    load_runtime_paths()
    raise SystemExit(launch_wsl() if os.name=="nt" and not os.getenv("PERF_NATIVE") else main())
