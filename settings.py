"""KunlunPulse 配置默认值。文件只需提供要覆盖的字段。"""
import os
from copy import deepcopy
from pathlib import Path

import yaml

from matrix import BANDS

DEFAULTS = {
    "model": dict(name="glm-5.3-flash", protocol="openai", url="",
                  api_key_env="MODEL_API_KEY", tokenizer="auto"),
    "perf": dict(mode="custom", buckets=list(BANDS), concurrency=[1, 4],
                 temperature=None, max_tokens=4096, stream=True,
                 connect_timeout=60, read_timeout=600),
    "warmup": dict(enabled=True, mode="standard", number=8, number_by_bucket={},
                   multiplier=1, min_number=8, max_number=128, token_budget=2000000,
                   max_tokens=1, after_wait_seconds=0),
    "execution": dict(concurrency_cooldown=0, bucket_cooldown=120, continue_on_error=True),
    "report": dict(retention="full", html=True, excel=True,
                   include_warmup=True, include_failure_details=True),
}
OPTIONAL = {"perf": {"total", "total_by_concurrency"}, "model": {"dataset_tokenizer"}}


def load_config(path: Path):
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf8"))
    except yaml.YAMLError:
        raise ValueError("YAML 格式错误，请检查缩进和引号") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), dict):
        raise ValueError("请在配置文件中填写 model 段")
    # 密钥不进入配置快照、报告或命令行参数。
    inline = raw["model"].pop("api_key", None)
    if inline is not None and not isinstance(inline, str):
        raise ValueError("model.api_key 请使用引号包裹的字符串")
    cfg = deepcopy(DEFAULTS)
    for section, values in raw.items():
        if section not in cfg:
            raise ValueError(f"未知配置段 {section}")
        if section == "warmup" and type(values) is int:
            if values < 0:
                raise ValueError("warmup 必须是非负整数")
            values = dict(enabled=values > 0, mode="fixed", number=values)
        if not isinstance(values, dict):
            raise ValueError(f"{section} 应为配置映射，warmup 也可以直接填次数")
        for key in values:
            if key not in cfg[section] and key not in OPTIONAL.get(section, set()):
                raise ValueError(f"未知配置项 {section}.{key}")
        cfg[section].update(values)
    for field in ("buckets", "concurrency"):
        items = cfg["perf"][field]
        if not isinstance(items, list):
            items = [items]
        if not items:
            raise ValueError(f"perf.{field} 不能为空")
        if field == "concurrency" and any(type(p) is not int or p < 1 for p in items):
            raise ValueError("perf.concurrency 请填正整数，例如 8 或 [1, 8]")
        if field == "buckets" and any(not isinstance(b, str) or b not in BANDS for b in items):
            raise ValueError("perf.buckets 仅支持 " + "、".join(BANDS))
        cfg["perf"][field] = items
    overrides = cfg["warmup"]["number_by_bucket"]
    if not isinstance(overrides, dict) or any(b not in BANDS for b in overrides):
        raise ValueError("warmup.number_by_bucket 仅支持 " + "、".join(BANDS))
    env_name = cfg["model"]["api_key_env"]
    if not isinstance(env_name, str):
        raise ValueError("model.api_key_env 应为环境变量名")
    api_key = (inline or "").strip() or (os.getenv(env_name, "").strip() if env_name else "")
    return cfg, api_key
