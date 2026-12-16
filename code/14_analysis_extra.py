"""补充分析：
T9  第二个分割模型（SegFormer）与 Mask2Former 之间的差异，作为"传统方法内部分歧"的参照尺度；
    并把各大模型分别与两个分割模型比较（全样本 2,873 张）。
T10 四模型对比（含 GLM-5.4 旗舰，全样本）：2 厂商 × 轻量/旗舰，一致性、稳定性与成本。
结果写入 results/tables/T9_*.csv、T10_*.csv，并追加到 summary.md。"""
import numpy as np, pandas as pd
from analysis_common import *

OUT = ROOT / "results/tables"
w = pd.read_csv(ROOT / "results/analysis_wide.csv")
md = []
ALL = MODELS
PRICE2 = PRICE

# ---------- T9 分割模型之间 ----------
sf_path = sorted((ROOT / "results").glob("segformer_segformer-*.csv"))  # 13_segformer.py 的原始输出
if sf_path:
    sf = pd.read_csv(sf_path[0]).drop_duplicates("uuid")
    tag = sf_path[0].stem.replace("segformer_", "")
    d = w.merge(sf, on="uuid")
    d["sf_all"] = d.sf_veg + d.sf_terrain
    rows = []
    def add(name, pred, ref, refname, df):
        a = agreement(df[pred], df[ref])
        lo, hi = cluster_boot(df.reset_index(drop=True), lambda x: {"MAE": agreement(x[pred], x[ref])["MAE"], "CCC": agreement(x[pred], x[ref])["CCC"]}, B=300)
        rows.append(dict(比较=f"{name} vs {refname}", n=a["n"], MAE=a["MAE"], 偏差=a["bias"], CCC=a["CCC"], pearson=a["pearson"],
                         MAE_CI=f"[{lo.MAE:.2f}, {hi.MAE:.2f}]", CCC_CI=f"[{lo.CCC:.3f}, {hi.CCC:.3f}]"))
    add(f"SegFormer-{tag}", "sf_veg", "seg_veg", "Mask2Former", d)
    for k in MODELS:
        add(MODELS[k], f"{k}_ts", "sf_veg", f"SegFormer-{tag}", d)
    t9 = pd.DataFrame(rows); t9.round(3).to_csv(OUT / "T9_two_segmenters.csv", index=False, encoding="utf-8-sig")
    md.append(("T9 两个分割模型之间的差异，以及大模型相对 SegFormer 的一致性（乔灌木口径）", t9.round(3)))
    # 按情境组看两个分割模型的分歧
    rows = []
    for g, x in d.groupby("stratum"):
        a = agreement(x.sf_veg, x.seg_veg); rows.append(dict(情境=g, n=a["n"], MAE=a["MAE"], 偏差=a["bias"], CCC=a["CCC"]))
    t9b = pd.DataFrame(rows).set_index("情境").reindex(STRATA)
    t9b.round(3).to_csv(OUT / "T9b_segmenters_by_stratum.csv", encoding="utf-8-sig")
    md.append(("T9b SegFormer 与 Mask2Former 的差异（按情境）", t9b.round(3)))
    d[["uuid", "sf_veg", "sf_terrain", "sf_all"]].to_csv(ROOT / "results/analysis_segformer.csv", index=False, encoding="utf-8-sig")

# ---------- T10 四模型对比 ----------
# GLM-5.4 已并入主分析（analysis_common.MODELS），主分析宽表即四个模型都有结果的 2,873 张图片
x = w.reset_index(drop=True)
rows = []
for k in ALL:
    a = agreement(x[f"{k}_ts"], x.seg_veg)
    lo, hi = cluster_boot(x, lambda y: {"MAE": agreement(y[f"{k}_ts"], y.seg_veg)["MAE"], "bias": agreement(y[f"{k}_ts"], y.seg_veg)["bias"]}, B=500)  # 与 T2 同一次重抽样（B=500，种子 0）
    calls = load_calls(k)
    calls = calls[calls.uuid.isin(x.uuid)]
    wide = calls.pivot_table(index="uuid", columns="rep", values="trees_shrubs").dropna()
    pin, pout = PRICE2[k]
    cost = (calls.prompt_tokens.mean() * pin + calls.completion_tokens.mean() * pout) / 1e6 * 1000
    rows.append(dict(厂商="字节豆包" if k.startswith("doubao") else "智谱 GLM", 定位="旗舰" if k in ("doubao_pro", "glm_54") else "轻量", 模型=ALL[k],
                     n=a["n"], MAE=a["MAE"], MAE_CI=f"[{lo.MAE:.2f}, {hi.MAE:.2f}]", 偏差=a["bias"], 偏差_CI=f"[{lo.bias:.2f}, {hi.bias:.2f}]",
                     CCC=a["CCC"], ICC1=icc1(wide.values) if len(wide) > 10 else np.nan, 图内SD=wide.std(axis=1, ddof=1).mean(),
                     平均思考token=calls.reasoning_tokens.fillna(0).mean(), 每千张费用_元=cost))
t10 = pd.DataFrame(rows); t10.round(3).to_csv(OUT / "T10_four_models.csv", index=False, encoding="utf-8-sig")
md.append((f"T10 四模型对比（n = {len(x)}，乔灌木口径，相对 Mask2Former）", t10.round(3)))
# 旗舰减轻量：两家厂商各自的差值
diff = []
for v, (lite, flag) in {"字节豆包": ("doubao_lite", "doubao_pro"), "智谱 GLM": ("glm_flash", "glm_54")}.items():
    dd = x[f"{flag}_ts"] - x[f"{lite}_ts"]
    diff.append(dict(厂商=v, 旗舰减轻量_均值=dd.mean(), 标准误=dd.std(ddof=1) / np.sqrt(len(dd)), 旗舰与轻量相关=x[f"{flag}_ts"].corr(x[f"{lite}_ts"])))
t10b = pd.DataFrame(diff); t10b.round(3).to_csv(OUT / "T10b_flagship_minus_lite.csv", index=False, encoding="utf-8-sig")
md.append(("T10b 同厂商旗舰减轻量的估计值差", t10b.round(3)))
x.to_csv(ROOT / "results/analysis_subset4.csv", index=False, encoding="utf-8-sig")

with open(OUT / "summary_extra.md", "w", encoding="utf-8") as f:
    for title, df in md: f.write(f"## {title}\n\n{df.to_markdown()}\n\n")
print((OUT / "summary_extra.md").read_text(encoding="utf-8"))
