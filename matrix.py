"""标准压测档位与执行计划。"""
from pathlib import Path
import math
import os

# 标称 K、输入下限、上限、并发上限
BANDS = {
    '128k': (128,112000,144000,32),
    '200k': (200,180000,220000,16),
}
NUM = {1:20,4:40,8:60,16:80,32:120,64:200,128:400}


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"要求整数 >= {minimum}，收到 {n!r}")
    return n


def warmups(w, bucket, p, override):
    if override is not None:
        return integer(override)
    if not w["enabled"]:
        return 0
    if bucket in w["number_by_bucket"]:
        return integer(w["number_by_bucket"][bucket])
    if w["mode"] == "parallel":
        low = integer(w["min_number"])
        return min(integer(w["max_number"], low), max(low, p * integer(w["multiplier"], 1)))
    n = integer(w["number"])
    if w["mode"] == "fixed":
        return n
    if w["mode"] != "standard":
        raise ValueError("未知预热模式")
    budget = integer(w["token_budget"])
    return min(n, max(4, budget // (1024 * BANDS[bucket][0]))) if budget else n


def tokenizer(model):
    value = model["tokenizer"]
    if value != "auto":
        return value
    name = model["name"].lower()
    choices = {"glm":"zai-org/GLM-4.6", "deepseek deep-seek":"deepseek-ai/DeepSeek-V3",
               "minimax mini-max":"MiniMaxAI/MiniMax-M2","kimi moonshot":"moonshotai/Kimi-K2-Thinking",
               "qwen tongyi":"Qwen/Qwen3-235B-A22B","llama":"meta-llama/Llama-3.1-8B-Instruct",
               "mistral":"mistralai/Mistral-7B-Instruct-v0.3","baichuan":"baichuan-inc/Baichuan2-13B-Chat",
               "yi- yi_":"01-ai/Yi-1.5-34B-Chat","gemma gemini":"google/gemma-2-2b",
               "claude anthropic gpt openai":"Xenova/gpt-4o","phi- phi_ phi3":"microsoft/Phi-3-mini-4k-instruct"}
    repo = next((v for k,v in choices.items() if any(x in name for x in k.split())), "zai-org/GLM-4.6")
    local = Path(os.getenv("PERF_TOKENIZERS",str(Path.home()/".cache"/"kunlunpulse"/"tokenizers"))) / repo.split("/")[-1].lower()
    return str(local.resolve()) if (local/"tokenizer.json").exists() else repo


def plan(cfg, cli):
    perf, w, ex = cfg["perf"], cfg["warmup"], cfg["execution"]
    mode = cli.profile or perf["mode"]
    if mode not in ("standard", "custom") or cfg["model"]["protocol"] not in ("openai","anthropic"):
        raise ValueError("不支持的模式或协议")
    for delay in [w["after_wait_seconds"], ex["bucket_cooldown"], ex["concurrency_cooldown"]]:
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("等待时间必须为非负有限数")
    for key in ["connect_timeout","read_timeout","max_tokens"]:
        integer(perf[key],1)
    integer(w["max_tokens"])
    buckets = cli.bucket.split(",") if cli.bucket is not None else (list(BANDS) if mode=="standard" else perf["buckets"])
    if len(set(buckets)) != len(buckets):
        raise ValueError("数据集不能重复")
    for b in buckets:
        if b not in BANDS:
            raise ValueError(f"未知档位 {b}，仅支持 " + "、".join(BANDS))
        ladder = [1, 8, BANDS[b][3]] if mode=="standard" else perf["concurrency"]
        if cli.concurrency:
            ladder = list(map(int,cli.concurrency.split(",")))
        for p in sorted(set(ladder)):
            integer(p,1)
            if mode=="standard" and p > BANDS[b][3]:
                continue
            n = NUM.get(p, 100)
            if mode == "custom":
                default = perf.get("total", "auto")
                if default == "auto":
                    default = n
                n = perf.get("total_by_concurrency", {}).get(p, default)
            yield dict(bucket=b, parallel=p, total=integer(cli.total if cli.total is not None else n,1),
                       warmup=warmups(w,b,p,cli.warmup), tokenizer=tokenizer(cfg["model"]))
