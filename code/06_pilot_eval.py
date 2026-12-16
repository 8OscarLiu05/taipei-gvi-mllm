"""试点评估：大模型估计值 vs Mask2Former 分割结果；重复调用一致性。"""
import json, pandas as pd, numpy as np
from common import ROOT
s = pd.read_csv(ROOT / "data/pilot_sample.csv")
s["seg_veg"] = s.Vegetation / s.Total * 100               # 乔灌木（Mapillary Vistas 的 Vegetation 类）
s["seg_all"] = (s.Vegetation + s.Terrain) / s.Total * 100  # 加上 Terrain（草地/土地）
rows = []
for m in ["doubao_lite", "doubao_pro", "glm_flash"]:
    d = pd.DataFrame([json.loads(l) for l in open(ROOT / f"results/pilot/vlm_{m}.jsonl", encoding="utf-8")])
    print(f"{m}: 调用 {len(d)}, 失败 {d.error.notna().sum()}, 无法解析 {d.trees_shrubs.isna().sum()}")
    d["all"] = d.trees_shrubs + d.grass_ground
    p = d.pivot_table(index="uuid", columns="rep", values=["trees_shrubs", "all"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    x = s.set_index("uuid").join(p)
    for tgt, col in [("seg_veg", "trees_shrubs"), ("seg_all", "all")]:
        e = x[f"{col}_0"] - x[tgt]
        rows.append(dict(model=m, 对照=tgt, MAE=e.abs().mean(), 平均偏差=e.mean(), Pearson=x[[f"{col}_0", tgt]].corr().iloc[0, 1],
                         Spearman=x[[f"{col}_0", tgt]].corr("spearman").iloc[0, 1],
                         两次重复差均值=(x[f"{col}_0"] - x[f"{col}_1"]).abs().mean()))
r = pd.DataFrame(rows).round(2); print(r.to_string(index=False))
# 逐图对照
d = {m: pd.DataFrame([json.loads(l) for l in open(ROOT / f"results/pilot/vlm_{m}.jsonl", encoding="utf-8")]).query("rep==0").set_index("uuid") for m in ["doubao_lite", "doubao_pro", "glm_flash"]}
t = s.set_index("uuid")[["lighting_condition", "glare", "seg_veg", "seg_all"]].round(1)
for m, dm in d.items(): t[m] = dm.trees_shrubs.astype(str) + "+" + dm.grass_ground.astype(str)
print(t.reset_index(drop=True).to_string())
