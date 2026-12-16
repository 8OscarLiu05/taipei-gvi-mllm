"""汇总正式实验的调用次数、失败数、token 用量和累计费用（按官方单价估算，以平台账单为准）。"""
import json, sys
from common import ROOT
sys.path.insert(0, str(ROOT / "code"))
import importlib.util
spec = importlib.util.spec_from_file_location("m", ROOT / "code/05_vlm_measure.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
total = 0
for key, cfg in m.MODELS.items():
    f = ROOT / f"results/vlm_{key}.jsonl"
    if not f.exists(): continue
    L = [json.loads(l) for l in f.open(encoding="utf-8")]
    ok = [d for d in L if d["error"] is None]
    tin = sum(d["prompt_tokens"] or 0 for d in L); tout = sum(d["completion_tokens"] or 0 for d in L)
    cost = tin / 1e6 * cfg["price_in"] + tout / 1e6 * cfg["price_out"]; total += cost
    print(f"{key:12s} 成功 {len(ok):5d}  失败 {len(L)-len(ok):3d}  无法解析 {sum(d['trees_shrubs'] is None for d in ok):3d}  费用约 {cost:6.2f} 元")
print(f"合计约 {total:.2f} 元")
