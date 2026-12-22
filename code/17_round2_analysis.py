"""第二轮修改的补充计算（不调用任何 API，只用已有调用记录与分割结果）。
T11 取整比例：2,873 张分析样本上全部有效调用中，乔灌木估计值为 5 的整数倍的比例。
T3b 稳定性：在 2,873 张分析样本中、四个模型 3 次调用均有效的共同图片上重算 ICC(1,1) 等指标。
T13 按"分割参照与模型估计的均值"分档的平均偏差（50 m 网格聚类自助法 95% 置信区间）。
T14 按均值分档重做的绝对差回归（网格聚类稳健标准误），与表 7 对照。
T15 图 6 各格平均偏差的网格聚类自助法 95% 置信区间（分割参照分档、均值分档、情境组）。
T16 台北子集 198,550 张全量处理的费用估算（按表 5 的单次调用费用）。
另输出人工参照样本中未进入分析样本的图片及其原因。
自助法：B=500，随机种子 0，与 10_analysis.py 一致。"""
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
from analysis_common import *

OUT = ROOT / "results/tables"
w = pd.read_csv(ROOT / "results/analysis_wide.csv")
ks = list(MODELS)
md = []
BINS = [-np.inf, 5, 15, 30, np.inf]

# ---------- T11 取整比例 ----------
rows = []
calls = {k: load_calls(k) for k in ks}
for k in ks:
    d = calls[k][calls[k].uuid.isin(w.uuid)]
    big = d[d.trees_shrubs >= 10]                            # 去掉 0 和很小的值，随机期望约 20%
    rows.append(dict(模型=MODELS[k], 有效调用=len(d), 五的整数倍比例=(np.isclose(d.trees_shrubs % 5, 0)).mean(),
                     整数比例=np.isclose(d.trees_shrubs % 1, 0).mean(), 不低于10时五的整数倍比例=np.isclose(big.trees_shrubs % 5, 0).mean()))
t11 = pd.DataFrame(rows); t11.round(4).to_csv(OUT / "T11_rounding.csv", index=False, encoding="utf-8-sig")
md.append(("T11 取整比例（2,873 张分析样本上的全部有效调用）", t11.round(4)))

# ---------- T3b 稳定性（共同图片） ----------
wides = {k: calls[k][calls[k].uuid.isin(w.uuid)].pivot_table(index="uuid", columns="rep", values="trees_shrubs").dropna() for k in ks}
common = set.intersection(*[set(x.index) for x in wides.values()])
rows = []
for k in ks:
    x = wides[k].loc[sorted(common)]; sd = x.std(axis=1, ddof=1)
    rows.append(dict(模型=MODELS[k], 图片数=len(x), ICC1=icc1(x.values), 图内标准差均值=sd.mean(), 图内标准差P90=sd.quantile(0.9),
                     三次完全相同比例=(x.nunique(axis=1) == 1).mean(), 极差超10个百分点比例=((x.max(1) - x.min(1)) > 10).mean()))
t3b = pd.DataFrame(rows); t3b.round(4).to_csv(OUT / "T3b_stability_common.csv", index=False, encoding="utf-8-sig")
md.append((f"T3b 重复调用稳定性（分析样本中四个模型 3 次调用均有效的 {len(common)} 张图片）", t3b.round(3)))
short = [u for u in w.uuid if u not in common]
md.append(("分析样本中有效调用不足 3 次的图片", pd.DataFrame([dict(uuid=u, **{MODELS[k]: int(w.loc[w.uuid == u, f"{k}_n"].iloc[0]) for k in ks}) for u in short])))

# ---------- 分组偏差的聚类自助法 ----------
def boot_mean(d, B=500, seed=0):
    rng = np.random.default_rng(seed)
    g = d.groupby("cell50")["e"].agg(["sum", "size"])
    S, N = g["sum"].values, g["size"].values
    idx = rng.integers(0, len(g), size=(B, len(g)))
    m = S[idx].sum(1) / N[idx].sum(1)
    return np.quantile(m, 0.025), np.quantile(m, 0.975)

rows = []
for k in ks:
    d = w.assign(e=w[f"{k}_ts"] - w.seg_veg)
    d["mean_bin"] = pd.cut((w[f"{k}_ts"] + w.seg_veg) / 2, BINS, labels=GVI_BINS, right=False).astype(str)
    for col, how in [("gvi_bin", "分割参照分档"), ("mean_bin", "均值分档"), ("stratum", "情境组")]:
        for lv, x in d.groupby(col):
            lo, hi = boot_mean(x)
            rows.append(dict(模型=MODELS[k], 分组方式=how, 组=lv, n=len(x), 平均偏差=x.e.mean(), CI_lo=lo, CI_hi=hi, 置信区间不含0=(lo > 0) or (hi < 0)))
t15 = pd.DataFrame(rows); t15.round(4).to_csv(OUT / "T15_bias_cells_ci.csv", index=False, encoding="utf-8-sig")
t13 = t15[t15.分组方式 != "情境组"].pivot_table(index=["模型", "组"], columns="分组方式", values=["n", "平均偏差"]).round(2)
t13.to_csv(OUT / "T13_bias_by_meanbin.csv", encoding="utf-8-sig")
md.append(("T13 两种分档方式下的平均偏差", t13))
md.append(("T15 图 6 各格平均偏差及网格聚类自助法 95% 置信区间", t15.round(2)))

# ---------- T14 均值分档的回归 ----------
s = w.copy()
s["quality2"] = s.quality.fillna("unknown"); s["view2"] = s.view_direction.fillna("unknown")
s["stratum_c"] = pd.Categorical(s.stratum, categories=STRATA)
rows = []
for k in ks:
    s["absdiff"] = (s[f"{k}_ts"] - s.seg_veg).abs()
    s["mbin_c"] = pd.Categorical(pd.cut((s[f"{k}_ts"] + s.seg_veg) / 2, BINS, labels=GVI_BINS, right=False).astype(str), categories=GVI_BINS)
    m = smf.ols("absdiff ~ C(stratum_c) + C(mbin_c) + C(quality2) + C(view2)", data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.cell50)[0]})
    for term in m.params.index:
        rows.append(dict(模型=MODELS[k], 变量=term, 系数=m.params[term], 稳健标准误=m.bse[term], p值=m.pvalues[term], R2=m.rsquared, n=int(m.nobs)))
t14 = pd.DataFrame(rows); t14.round(4).to_csv(OUT / "T14_regression_meanbin.csv", index=False, encoding="utf-8-sig")
md.append(("T14 绝对差回归（绿视率档按两法均值划分）", t14.pivot_table(index="变量", columns="模型", values="系数").round(2)))

# ---------- T16 全量费用估算 ----------
N_ALL = 198550
t5_cost = {"豆包 2.1 Lite": 1.22, "豆包 2.1 Pro": 9.27, "GLM-5.3-Flash": 0.99, "GLM-5.4": 9.96}   # 论文表 5 的每千张单次调用费用（元）
t16 = pd.DataFrame([dict(模型=m, 每千张单次费用_元=c, 全量单次调用_元=c * N_ALL / 1000, 全量三次调用_元=3 * c * N_ALL / 1000) for m, c in t5_cost.items()])
t16.round(1).to_csv(OUT / "T16_full_cost.csv", index=False, encoding="utf-8-sig")
md.append(("T16 台北子集 198,550 张全量处理的费用估算（元）", t16.round(1)))

# ---------- 人工参照样本核对 ----------
m_ = pd.read_csv(ROOT / "data/main_sample.csv")
gt = m_[m_.is_gt]
OKIMG = set((ROOT / "data/downloaded_images.txt").read_text(encoding="utf-8").split())
blocked = set(m_.uuid[[(u in OKIMG) for u in m_.uuid]]) - set(calls["glm_flash"].uuid)
rows = [dict(uuid=u, 原因="已下载，GLM-5.3-Flash 三次调用均被审核拦截" if u in blocked else ("未下载" if not (u in OKIMG) else "其他"))
        for u in gt.uuid if u not in set(w.uuid)]
md.append((f"人工参照样本 {len(gt)} 张中未进入分析样本的图片（进入 {gt.uuid.isin(w.uuid).sum()} 张）", pd.DataFrame(rows)))

with open(OUT / "summary_round2.md", "w", encoding="utf-8") as f:
    for title, df in md: f.write(f"## {title}\n\n{df.to_markdown()}\n\n")
print((OUT / "summary_round2.md").read_text(encoding="utf-8"))
