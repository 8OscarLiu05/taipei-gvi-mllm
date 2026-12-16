"""公共工具：读取 .env 密钥、路径常量。"""
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
def load_env():
    if not (ROOT / ".env").exists(): return          # 只做分析、不调用接口时不需要密钥
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
load_env()
