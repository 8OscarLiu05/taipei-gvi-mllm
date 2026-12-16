"""主分析（不依赖人工真值的部分）：
T1 样本描述；T2 与分割结果的一致性（含 50 米网格聚类自助法 95% 置信区间）；
T3 重复调用稳定性；T4 按情境分组的一致性；T5 偏差的回归分解（网格聚类稳健标准误）；
T6 成本与耗时；T7 网格尺度的空间一致性。结果写入 results/tables/。"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from analysis_common import *

OUT = ROOT / "results/tables"; OUT.mkdir(parents=True, exist_ok=True)
s, L = merged()
models = list(MODELS)
# 主分析只用四个模型都有至少 1 次有效结果的图片
s = s.dropna(subset=[f"{k}_ts" for k in models]).reset_index(drop=True)
print("分析样本:", len(s), "张；50 米网格:", s.cell50.nunique())
md = []

# ---------- T1 样本描述 ----------
t1 = s.groupby("stratum").agg(图片数=("uuid", "size"), 序列数=("sequence_id", "nunique"),
                              分割绿视率均值=("seg_veg", "mean"), 分割绿视率中位数=("seg_veg", "median")).reindex(STRATA)
t1.loc["合计"] = [len(s), s.sequence_id.nunique(), s.seg_veg.mean(), s.seg_veg.median()]
t1.round(2).to_csv(OUT / "T1_sample.csv", encoding="utf-8-sig"); md.append(("T1 样本构成", t1.round(2)))

# ---------- T2 一致性 ----------
rows = []
for k in models:
    for ref, col in [("seg_veg", f"{k}_ts"), ("seg_all", f"{k}_all")]:
        a = agreement(s[col], s[ref])
        lo, hi = cluster_boot(s, lambda d: {m: v for m, v in agreement(d[col], d[ref]).items() if m in ("MAE", "bias", "CCC", "pearson")}, B=500)
        rows.append(dict(模型=MODELS[k], 对照口径="乔灌木(Vegetation)" if ref == "seg_veg" else "全部植被(Veg+Terrain)", **{m: a[m] for m in ["n", "MAE", "bias", "RMSE", "pearson", "spearman", "CCC", "LoA_low", "LoA_high"]},
                         MAE_CI=f"[{lo.MAE:.2f}, {hi.MAE:.2f}]", bias_CI=f"[{lo.bias:.2f}, {hi.bias:.2f}]", CCC_CI=f"[{lo.CCC:.3f}, {hi.CCC:.3f}]"))
t2 = pd.DataFrame(rows); t2.round(3).to_csv(OUT / "T2_agreement.csv", index=False, encoding="utf-8-sig"); md.append(("T2 与分割结果的一致性（3 次均值）", t2.round(3)))
# 仅用第 1 次调用（rep0）的一致性，作为"只调用一次"情形的对照
t2b = pd.DataFrame([dict(模型=MODELS[k], **{m: v for m, v in agreement(s[f"{k}_ts_r0"].dropna(), s.loc[s[f"{k}_ts_r0"].notna(), "seg_veg"]).items() if m in ("n", "MAE", "bias", "CCC")}) for k in models])
t2b.round(3).to_csv(OUT / "T2b_agreement_rep0.csv", index=False, encoding="utf-8-sig"); md.append(("T2b 只用第 1 次调用的一致性", t2b.round(3)))

# ---------- T3 稳定性 ----------
rows = []
for k in models:
    w = L[L.model == k].pivot_table(index="uuid", columns="rep", values="trees_shrubs").dropna()
    sd = w.std(axis=1, ddof=1)
    rows.append(dict(模型=MODELS[k], 三次齐全图片数=len(w), ICC1=icc1(w.values), 图内标准差均值=sd.mean(), 图内标准差P90=sd.quantile(0.9),
                     三次完全相同比例=(w.nunique(axis=1) == 1).mean(), 极差超10个百分点比例=((w.max(1) - w.min(1)) > 10).mean()))
t3 = pd.DataFrame(rows); t3.round(3).to_csv(OUT / "T3_stability.csv", index=False, encoding="utf-8-sig"); md.append(("T3 重复调用稳定性（乔灌木口径）", t3.round(3)))

# ---------- T4 按情境分组 ----------
rows = []
for k in models:
    for g, d in s.groupby("stratum"):
        a = agreement(d[f"{k}_ts"], d.seg_veg)
        rows.append(dict(模型=MODELS[k], 情境=g, n=a["n"], MAE=a["MAE"], bias=a["bias"], CCC=a["CCC"]))
    for g, d in s.groupby("gvi_bin"):
        a = agreement(d[f"{k}_ts"], d.seg_veg)
        rows.append(dict(模型=MODELS[k], 情境="绿视率档:" + g, n=a["n"], MAE=a["MAE"], bias=a["bias"], CCC=a["CCC"]))
t4 = pd.DataFrame(rows); t4.round(3).to_csv(OUT / "T4_by_condition.csv", index=False, encoding="utf-8-sig")
md.append(("T4 按情境与绿视率档分组（相对分割，乔灌木口径）", t4.pivot_table(index="情境", columns="模型", values=["MAE", "bias"]).round(2)))

# ---------- T5 回归分解 ----------
rows = []
s["quality2"] = s.quality.fillna("unknown"); s["view2"] = s.view_direction.fillna("unknown")
s["stratum_c"] = pd.Categorical(s.stratum, categories=STRATA); s["gvi_bin_c"] = pd.Categorical(s.gvi_bin, categories=GVI_BINS)
for k in models:
    s["diff"] = s[f"{k}_ts"] - s.seg_veg; s["absdiff"] = s["diff"].abs()
    for y in ["diff", "absdiff"]:
        f = f"{y} ~ C(stratum_c) + C(gvi_bin_c) + C(quality2) + C(view2)"
        m = smf.ols(f, data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.cell50)[0]})
        for term in m.params.index:
            rows.append(dict(模型=MODELS[k], 因变量="偏差" if y == "diff" else "绝对误差", 变量=term, 系数=m.params[term],
                             稳健标准误=m.bse[term], p值=m.pvalues[term], R2=m.rsquared, n=int(m.nobs)))
t5 = pd.DataFrame(rows); t5.round(4).to_csv(OUT / "T5_regression.csv", index=False, encoding="utf-8-sig")
md.append(("T5 绝对误差的回归（网格聚类稳健标准误）", t5[t5.因变量 == "绝对误差"].pivot_table(index="变量", columns="模型", values="系数").round(2)))

# ---------- T6 成本与耗时 ----------
rows = []
for k in models:
    d = L[L.model == k]
    pin, pout = PRICE[k]
    cost_call = d.prompt_tokens.mean() / 1e6 * pin + d.completion_tokens.mean() / 1e6 * pout
    rows.append(dict(模型=MODELS[k], 有效调用=len(d), 平均输入token=d.prompt_tokens.mean(), 平均输出token=d.completion_tokens.mean(),
                     平均思考token=d.reasoning_tokens.fillna(0).mean(), 每千张费用_元=cost_call * 1000,
                     平均耗时_秒=d.latency_s.mean(), 耗时P90_秒=d.latency_s.quantile(0.9)))
t6 = pd.DataFrame(rows); t6.round(3).to_csv(OUT / "T6_cost.csv", index=False, encoding="utf-8-sig"); md.append(("T6 成本与耗时（单次调用）", t6.round(3)))

# ---------- T7 空间一致性（50 米网格，至少 3 张图的网格） ----------
cols = ["seg_veg"] + [f"{k}_ts" for k in models]
grid = s.groupby("cell50").agg(n=("uuid", "size"), **{c: (c, "mean") for c in cols})
grid = grid[grid.n >= 3]
rows = []
q = grid.seg_veg.quantile(0.75)
top_seg = set(grid.index[grid.seg_veg >= q]); bot_seg = set(grid.index[grid.seg_veg <= grid.seg_veg.quantile(0.25)])
for k in models:
    c = f"{k}_ts"
    top = set(grid.index[grid[c] >= grid[c].quantile(0.75)]); bot = set(grid.index[grid[c] <= grid[c].quantile(0.25)])
    rows.append(dict(模型=MODELS[k], 网格数=len(grid), 网格均值Spearman=grid[c].corr(grid.seg_veg, method="spearman"),
                     网格均值MAE=(grid[c] - grid.seg_veg).abs().mean(),
                     最绿25pct网格重合_Jaccard=len(top & top_seg) / len(top | top_seg),
                     最不绿25pct网格重合_Jaccard=len(bot & bot_seg) / len(bot | bot_seg)))
t7 = pd.DataFrame(rows); t7.round(3).to_csv(OUT / "T7_spatial.csv", index=False, encoding="utf-8-sig"); md.append(("T7 50 米网格尺度的空间一致性", t7.round(3)))
grid.to_csv(OUT / "grid50.csv", encoding="utf-8-sig")
s.to_csv(ROOT / "results/analysis_wide.csv", index=False, encoding="utf-8-sig")

with open(OUT / "summary.md", "w", encoding="utf-8") as f:
    for title, df in md:
        f.write(f"## {title}\n\n{df.to_markdown()}\n\n")
print((OUT / "summary.md").read_text(encoding="utf-8"))
