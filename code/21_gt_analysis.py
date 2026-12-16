"""人工参照标注分析（论文 4.4 节）。只读取标注文件，不修改。
夜间 30 张有两次标注：首次在原始亮度下进行，暗处漏标较多；第二次提亮后全部重标（08b_annotate_night.py）。
默认用第二次的夜间标注；加参数 first 则夜间用首次标注，输出文件名带 _first 后缀，用于对照。其余 169 张始终用首次标注。
T18 各方法相对人工参照的准确性：全部 199 张、非夜间 169 张、夜间 30 张，以及各情境组；乔灌木与全部植被两种口径。
T19 多模态大模型与 Mask2Former 的配对比较：|模型−人工| − |分割−人工| 的均值及聚类自助法置信区间。
T20 画面亮度与"分割−人工"差值的关系：检验暗处植被是否因看不清而漏标。
T21 线性校准：按 50 m 网格分组的 10 折交叉验证（重复 50 次），比较校准前后的 MAE、偏差与 CCC。
T22 校准样本量：随机抽取 n 张做校准、其余图片做检验，重复 500 次。
自助法：以 50 m 网格为单元，B=500，随机种子 0，与全文一致。
用法: python code/21_gt_analysis.py [first]"""
import sys, json, numpy as np, pandas as pd
from PIL import Image
from analysis_common import *

OUT = ROOT / "results/tables"
rec = [json.loads(l) for l in open(ROOT / "results/gt_annotations.jsonl", encoding="utf-8")]
g = pd.DataFrame(rec).drop_duplicates("uuid", keep="last")          # 同一张图多次保存时以最后一次为准
FIRST = len(sys.argv) > 1 and sys.argv[1] == "first"; SUF = "_first" if FIRST else ""
if not FIRST:
    b = pd.DataFrame([json.loads(l) for l in open(ROOT / "results/gt_annotations_night_bright.jsonl", encoding="utf-8")]).drop_duplicates("uuid", keep="last")
    assert len(b) == 30 and not b.unsure.any()
    g = pd.concat([g[~g.uuid.isin(b.uuid)], b[g.columns]], ignore_index=True)
g["gt_ts"] = g.trees_shrubs; g["gt_all"] = g.trees_shrubs + g.grass_ground
w = pd.read_csv(ROOT / "results/analysis_wide.csv")
sf = pd.read_csv(ROOT / "results/analysis_segformer.csv")[["uuid", "sf_veg", "sf_all"]]
x = g[["uuid", "gt_ts", "gt_all", "seconds"]].merge(w, on="uuid").merge(sf, on="uuid").reset_index(drop=True)
x["night"] = x.stratum == "夜间"
def lum(u):
    a = np.asarray(Image.open(ROOT / f"images/{u}.jpg").convert("L"), float)
    return a.mean(), (a < 25).mean() * 100
L = np.array([lum(u) for u in x.uuid]); x["lum_mean"], x["dark_pct"] = L[:, 0], L[:, 1]
x.drop(columns=[c for c in ["diff", "absdiff"] if c in x]).to_csv(ROOT / f"results/analysis_gt{SUF}.csv", index=False, encoding="utf-8-sig")
print(f"标注 {len(g)} 张，进入分析样本 {len(x)} 张；夜间 {x.night.sum()} 张，非夜间 {(~x.night).sum()} 张，50 m 网格 {x.cell50.nunique()} 个")

M = {"Mask2Former": ("seg_veg", "seg_all"), "SegFormer-B5": ("sf_veg", "sf_all")}
M.update({MODELS[k]: (f"{k}_ts", f"{k}_all") for k in MODELS})
CAL = {"乔灌木": (0, "gt_ts"), "全部植被": (1, "gt_all")}
md = []

# ---------- T18 ----------
subs = {"全部": np.ones(len(x), bool), "非夜间": ~x.night.values, "夜间": x.night.values}
subs.update({s: (x.stratum == s).values for s in STRATA if s != "夜间"})
rows = []
for cal, (i, ref) in CAL.items():
    for sn, mask in subs.items():
        d = x[mask].reset_index(drop=True)
        for m, cols in M.items():
            a = agreement(d[cols[i]], d[ref])
            lo, hi = cluster_boot(d, lambda q: {k: v for k, v in agreement(q[cols[i]], q[ref]).items() if k in ("MAE", "bias", "CCC")}, B=500)
            rows.append(dict(口径=cal, 样本=sn, 方法=m, n=a["n"], MAE=a["MAE"], MAE_lo=lo.MAE, MAE_hi=hi.MAE, 偏差=a["bias"], 偏差_lo=lo.bias, 偏差_hi=hi.bias,
                             RMSE=a["RMSE"], r=a["pearson"], rho=a["spearman"], CCC=a["CCC"], CCC_lo=lo.CCC, CCC_hi=hi.CCC, 人工均值=d[ref].mean()))
t18 = pd.DataFrame(rows); t18.round(8).to_csv(OUT / f"T18_gt_accuracy{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T18 相对人工参照的准确性", t18.round(3)))

# ---------- T19 配对比较 ----------
rows = []
for cal, (i, ref) in CAL.items():
    for sn in ["全部", "非夜间", "夜间"]:
        d = x[subs[sn]].reset_index(drop=True)
        for m, cols in M.items():
            if m == "Mask2Former": continue
            d["dd"] = (d[cols[i]] - d[ref]).abs() - (d[M["Mask2Former"][i]] - d[ref]).abs()
            lo, hi = cluster_boot(d, lambda q: {"dd": q.dd.mean()}, B=500)
            rows.append(dict(口径=cal, 样本=sn, 方法=m, n=len(d), 绝对误差差值=d.dd.mean(), lo=lo.dd, hi=hi.dd, 更接近人工的图片比例=(d.dd < 0).mean()))
t19 = pd.DataFrame(rows); t19.round(8).to_csv(OUT / f"T19_gt_paired{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T19 与 Mask2Former 的配对比较（负值表示比 Mask2Former 更接近人工）", t19.round(3)))

# ---------- T20 亮度 ----------
rows = []
for sn in ["全部", "非夜间", "夜间"]:
    d = x[subs[sn]]
    for m, cols in M.items():
        e = d[cols[0]] - d.gt_ts
        rows.append(dict(样本=sn, 方法=m, n=len(d), 差值与暗像素比例的rho=e.corr(d.dark_pct, method="spearman"), 差值与平均亮度的rho=e.corr(d.lum_mean, method="spearman")))
t20 = pd.DataFrame(rows); t20.round(4).to_csv(OUT / f"T20_gt_darkness{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T20 差值（方法−人工）与画面明暗的相关", t20.round(3)))
t20b = x.groupby("stratum")[["lum_mean", "dark_pct", "gt_ts", "seg_veg", "sf_veg", "seconds"]].agg(["mean", "median"]).reindex(STRATA)
md.append(("T20b 各情境组的亮度与人工值", t20b.round(2)))

# ---------- T21 校准（分组 10 折） ----------
def fit(a, b):
    k, c = np.polyfit(a, b, 1); return k, c
def cv(d, col, ref, reps=50, K=10, seed=0):
    rng = np.random.default_rng(seed); cells = d.cell50.unique(); P = np.zeros((reps, len(d)))
    for r in range(reps):
        fold = dict(zip(rng.permutation(cells), np.arange(len(cells)) % K)); f = d.cell50.map(fold).values
        for j in range(K):
            k, c = fit(d[col].values[f != j], d[ref].values[f != j]); P[r, f == j] = np.clip(k * d[col].values[f == j] + c, 0, 100)
    return P
rows = []
for cal, (i, ref) in CAL.items():
    for sn in ["非夜间", "全部"]:
        d = x[subs[sn]].reset_index(drop=True)
        for m, cols in M.items():
            P = cv(d, cols[i], ref); e = P - d[ref].values
            k, c = fit(d[cols[i]], d[ref]); a0 = agreement(d[cols[i]], d[ref])
            rows.append(dict(口径=cal, 样本=sn, 方法=m, n=len(d), 斜率=k, 截距=c, 校准前MAE=a0["MAE"], 校准后MAE=np.abs(e).mean(), 校准前偏差=a0["bias"], 校准后偏差=e.mean(),
                             校准前CCC=a0["CCC"], 校准后CCC=np.mean([lin_ccc(p, d[ref]) for p in P])))
t21 = pd.DataFrame(rows); t21["MAE降幅"] = 1 - t21.校准后MAE / t21.校准前MAE
t21.round(8).to_csv(OUT / f"T21_gt_calibration{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T21 线性校准（按网格分组的 10 折交叉验证，重复 50 次）", t21.round(3)))

# ---------- T22 校准样本量 ----------
rows = []
for sn in ["全部", "非夜间"]:
    d = x[subs[sn]].reset_index(drop=True)
    for m, cols in M.items():
        rng = np.random.default_rng(0); a, b = d[cols[0]].values, d.gt_ts.values
        for n in [10, 20, 30, 50, 80, 100, 120]:
            v = []
            for _ in range(500):
                p = rng.permutation(len(d)); tr, te = p[:n], p[n:]; k, c = fit(a[tr], b[tr]); v.append(np.abs(np.clip(k * a[te] + c, 0, 100) - b[te]).mean())
            rows.append(dict(样本=sn, 方法=m, 校准样本量=n, 检验MAE均值=np.mean(v), P2_5=np.quantile(v, .025), P97_5=np.quantile(v, .975)))
t22 = pd.DataFrame(rows); t22.round(8).to_csv(OUT / f"T22_gt_calibration_size{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T22 校准样本量与检验 MAE（乔灌木口径）", t22.pivot(index=["样本", "校准样本量"], columns="方法", values="检验MAE均值").round(3)))

# ---------- 绿视率档（以两法均值分档，避免回归均值效应） ----------
rows = []
for sn in ["全部", "非夜间"]:
    d = x[subs[sn]].reset_index(drop=True)
    for m, cols in M.items():
        q = (d[cols[0]] + d.gt_ts) / 2
        for lv, idx in d.groupby(pd.cut(q, [-np.inf, 5, 15, 30, np.inf], labels=GVI_BINS, right=False), observed=True).groups.items():
            rows.append(dict(样本=sn, 方法=m, 档=lv, n=len(idx), 平均偏差=(d.loc[idx, cols[0]] - d.loc[idx, "gt_ts"]).mean()))
t23 = pd.DataFrame(rows); t23.round(4).to_csv(OUT / f"T23_gt_bias_by_bin{SUF}.csv", index=False, encoding="utf-8-sig")
md.append(("T23 各绿视率档的平均偏差（按方法与人工的均值分档）", t23.pivot(index=["样本", "档"], columns="方法", values=["平均偏差", "n"]).round(2)))
p = x.gt_ts / 100; print("网格计点抽样误差（二项近似）对 MAE 的期望贡献：", round((np.sqrt(p * (1 - p) / 384) * 100 * np.sqrt(2 / np.pi)).mean(), 2), "个百分点")

with open(OUT / f"summary_gt{SUF}.md", "w", encoding="utf-8") as f:
    for t, df in md: f.write(f"## {t}\n\n{df.to_markdown()}\n\n")
print((OUT / f"summary_gt{SUF}.md").read_text(encoding="utf-8"))
