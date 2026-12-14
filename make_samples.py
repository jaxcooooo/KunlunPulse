"""Generate independent, deterministic synthetic prompts for a smoke run."""
import argparse
import json
from pathlib import Path
from random import Random

from matrix import BANDS, tokenizer
from settings import load_config

ROOT = Path(__file__).resolve().parent


def record(rng):
    return f"站点{rng.randrange(1000)}，温度{rng.randrange(40)}度，湿度{rng.randrange(100)}%，风速{rng.randrange(25)}米每秒。"


def samples(tok, bucket, count):
    size, low, high, _ = BANDS[bucket]
    target = size * 1024
    rng = Random(42)
    prefixes = ["".join(record(rng) for _ in range(target // 80)) for _ in range(4)]
    for i in range(count):
        text = prefixes[i % 4] + "".join(record(rng) for _ in range(target // 12))
        ids = tok.encode(text, add_special_tokens=False)
        messages = [{"role":"system","content":"请按要求分析气象观测记录。"},
                    {"role":"user","content":tok.decode(ids[:target-64]) + "\n请总结这组观测数据的主要特点。"}]
        tokens = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        length = len(getattr(tokens, "input_ids", tokens))
        if not low <= length <= high:
            raise ValueError(f"Input length {length} outside {low}..{high}")
        yield json.dumps(messages, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", choices=BANDS, default="128k")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--config", type=Path, default=ROOT/"config.yaml")
    cli = parser.parse_args()
    if cli.count < 1:
        parser.error("count must be positive")
    out = ROOT/"datasets"/f"kunlunpulse_zh_{cli.bucket}.jsonl"
    if out.exists():
        parser.error(f"{out.name} already exists")
    cfg, _ = load_config(cli.config)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer(cfg["model"]))
    lines = list(samples(tok, cli.bucket, cli.count))
    out.parent.mkdir(exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    print(out)
