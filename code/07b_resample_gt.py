"""真值子样本空间去重（v2）。
问题：研究区只有约 2 km × 2 km，同一路段常被多次拍摄，v1 真值样本中有 85 对图片相距不到 10 米。
做法：保留已经标注过的图片；其余名额在同一"情境组 × 绿视率档"内重新抽取，
要求每张新图与已选的所有真值图片相距至少 MIN_D 米，并且图片已成功下载。
原 v1 标记保存在 is_gt_v1 列。"""
import json, numpy as np, pandas as pd
from common import ROOT
MIN_D = 20
s = pd.read_csv(ROOT / "data/main_sample.csv")
if "is_gt_v1" not in s: s["is_gt_v1"] = s.is_gt
s["has_img"] = [(ROOT / f"images/{u}.jpg").exists() for u in s.uuid]
done = {json.loads(l)["uuid"] for l in open(ROOT / "results/gt_annotations.jsonl", encoding="utf-8")}
lat0 = np.radians(s.lat.mean())
s["x"] = np.radians(s.lon) * np.cos(lat0) * 6371000; s["y"] = np.radians(s.lat) * 6371000
quota = s[s.is_gt_v1].groupby(["stratum", "gvi_bin"]).size()          # 沿用 v1 的分层配额
sel = list(s.index[s.uuid.isin(done)])
def far(i):
    if not sel: return True
    return np.min(np.hypot(s.x[sel] - s.x[i], s.y[sel] - s.y[i])) >= MIN_D
short = 0
for (st, b), q in quota.items():
    have = sum((s.stratum[i] == st) and (s.gvi_bin[i] == b) for i in sel)
    pool = s[(s.stratum == st) & (s.gvi_bin == b) & s.has_img & ~s.index.isin(sel)].sample(frac=1, random_state=2026)
    for i in pool.index:
        if have >= q: break
        if far(i): sel.append(i); have += 1
    short += max(0, q - have)
s["is_gt"] = s.index.isin(sel)
s.drop(columns=["has_img", "x", "y"]).to_csv(ROOT / "data/main_sample.csv", index=False, encoding="utf-8-sig")
g = s[s.is_gt]
d = np.hypot(g.x.values[:, None] - g.x.values[None], g.y.values[:, None] - g.y.values[None]); np.fill_diagonal(d, np.inf)
print(f"真值样本 {len(g)} 张（保留已标注 {len(done)} 张，配额缺口 {short}）")
print(f"最近邻距离中位数 {np.median(d.min(1)):.1f} 米；10 米内的图片对 {(d[np.triu_indices(len(d), 1)] < 10).sum()}；序列数 {g.sequence_id.nunique()}")
print(pd.crosstab(g.stratum, g.gvi_bin, margins=True))
