"""分析公共模块：合并样本元数据、分割结果与四个大模型的估计值。
- 分割口径 A（seg_veg）：Mask2Former 的 Vegetation 类像素占比 ×100，即数据集自带的 green_view_index；
  对应大模型的 trees_shrubs（乔灌木）。
- 分割口径 B（seg_all）：Vegetation + Terrain 像素占比 ×100；对应大模型的 trees_shrubs + grass_ground。
  注意 Mapillary Vistas 的 Terrain 类包含草地，也包含裸土，口径 B 只作补充。
- 每个模型对每张图调用 3 次（rep 0/1/2），按 (uuid, rep) 去重，只保留成功的记录。"""
import json
import numpy as np, pandas as pd
from common import ROOT

MODELS = {"doubao_lite": "豆包 2.1 Lite", "doubao_pro": "豆包 2.1 Pro", "glm_flash": "GLM-5.3-Flash", "glm_54": "GLM-5.4"}
STRATA = ["白天常规", "雨天", "眩光", "黄昏黎明", "夜间"]
GVI_BINS = ["很低", "低", "中", "高"]
PRICE = {"doubao_lite": (0.8, 2.7), "doubao_pro": (6.0, 30.0), "glm_flash": (0.8, 2.8), "glm_54": (8.0, 28.0)}  # 元/百万 token（输入, 输出）


def load_sample():
    s = pd.read_csv(ROOT / "data/main_sample.csv")
    s = s[s.uuid.isin(set((ROOT / "data/downloaded_images.txt").read_text(encoding="utf-8").split()))].copy()          # 下载成功的图像
    s["seg_veg"] = s.Vegetation / s.Total * 100
    s["seg_all"] = (s.Vegetation + s.Terrain) / s.Total * 100
    lat0 = np.radians(s.lat.mean())
    s["x"] = np.radians(s.lon) * np.cos(lat0) * 6371000
    s["y"] = np.radians(s.lat) * 6371000
    s["cell50"] = (np.floor((s.x - s.x.min()) / 50)).astype(int).astype(str) + "_" + (np.floor((s.y - s.y.min()) / 50)).astype(int).astype(str)
    return s.reset_index(drop=True)


def load_calls(key):
    L = [json.loads(l) for l in open(ROOT / f"results/vlm_{key}.jsonl", encoding="utf-8")]
    d = pd.DataFrame(L)
    d = d[d.error.isna() & d.trees_shrubs.notna()].drop_duplicates(["uuid", "rep"], keep="first")
    d["all"] = d.trees_shrubs + d.grass_ground
    return d


def merged():
    """返回 (宽表, 长表)。宽表每张图一行，含各模型 3 次的均值与标准差。"""
    s = load_sample()
    longs = []
    for k in MODELS:
        d = load_calls(k)
        d["model"] = k
        longs.append(d)
        g = d.groupby("uuid")
        agg = pd.DataFrame({f"{k}_ts": g.trees_shrubs.mean(), f"{k}_all": g["all"].mean(),
                            f"{k}_ts_sd": g.trees_shrubs.std(ddof=1), f"{k}_n": g.size()})
        r0 = d[d.rep == 0].set_index("uuid")
        agg[f"{k}_ts_r0"] = r0.trees_shrubs
        s = s.merge(agg, left_on="uuid", right_index=True, how="left")
    return s, pd.concat(longs, ignore_index=True)


def lin_ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sxy = np.cov(x, y, ddof=0)[0, 1]
    return 2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def agreement(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    e = pred - ref
    return dict(n=len(e), MAE=np.abs(e).mean(), bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()),
                pearson=np.corrcoef(pred, ref)[0, 1], spearman=pd.Series(pred).corr(pd.Series(ref), method="spearman"),
                CCC=lin_ccc(pred, ref), LoA_low=e.mean() - 1.96 * e.std(ddof=1), LoA_high=e.mean() + 1.96 * e.std(ddof=1))


def cluster_boot(df, fn, cluster="cell50", B=1000, seed=0):
    """按 50 米网格整块重抽样的自助法置信区间（处理同一地点多张图的非独立性）。fn(df) 返回 dict。"""
    rng = np.random.default_rng(seed)
    groups = {c: g.index.values for c, g in df.groupby(cluster)}
    keys = list(groups)
    out = []
    for _ in range(B):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        out.append(fn(df.loc[idx]))
    out = pd.DataFrame(out)
    return out.quantile(0.025), out.quantile(0.975)


def icc1(wide):
    """单向随机效应 ICC(1,1)：wide 为 图片×重复次数 的矩阵（无缺失）。"""
    X = np.asarray(wide, float); n, k = X.shape
    gm = X.mean(); rm = X.mean(1)
    msb = k * ((rm - gm) ** 2).sum() / (n - 1)
    msw = ((X - rm[:, None]) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)
