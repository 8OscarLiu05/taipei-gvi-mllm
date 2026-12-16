"""正式抽样：从台北 Mapillary 街景中分层抽取 3000 张，并从中抽 200 张做人工真值。
设计：
- 排除全景图、试点用过的 20 张图；
- 情境配额：夜间 300、黄昏/黎明 300、有眩光 300、雨天 300，其余 1800 张为白天常规图片（按绿视率四档等量抽取）；
- 每个拍摄序列最多 15 张，减少相邻帧高度重复；
- 真值子样本 200 张：按"情境组 × 绿视率档"分层，等比例抽取。
输出 data/main_sample.csv（含 stratum、is_gt 两列）"""
import pandas as pd, numpy as np
from common import ROOT
rng = 2026
df = pd.read_csv(ROOT / "data_raw/city_meta_Pudong_Taipei_Singapore.csv")
pilot = set(pd.read_csv(ROOT / "data/pilot_sample.csv").uuid)
tp = df[(df.city == "Taipei") & (df.source == "Mapillary") & (df.pano_status == False)
        & df.green_view_index.notna() & ~df.uuid.isin(pilot)].copy()
tp["gvi_bin"] = pd.cut(tp.green_view_index, [-0.01, 0.05, 0.15, 0.30, 1.0], labels=["很低", "低", "中", "高"]).astype(str)
# 每个序列先随机打乱，只保留前 15 张作为候选
tp = tp.sample(frac=1, random_state=rng)
tp = tp[tp.groupby("sequence_id").cumcount() < 15]
def take(mask, n, name, by_bin=False):
    pool = tp[mask & ~tp.uuid.isin(chosen)]
    if by_bin:
        s = pd.concat([g.head(n // 4) for _, g in pool.groupby("gvi_bin")])
    else:
        s = pool.head(n)
    s = s.assign(stratum=name); chosen.update(s.uuid); return s
chosen = set()
parts = [take(tp.lighting_condition == "night", 300, "夜间"),
         take(tp.lighting_condition == "dusk/dawn", 300, "黄昏黎明"),
         take((tp.glare == True) & (tp.lighting_condition == "day"), 300, "眩光"),
         take((tp.weather == "rainy") & (tp.lighting_condition == "day") & (tp.glare == False), 300, "雨天"),
         take((tp.lighting_condition == "day") & (tp.glare == False) & tp.weather.isin(["clear", "cloudy"]), 1800, "白天常规", by_bin=True)]
s = pd.concat(parts)
# 真值子样本：每个情境组按比例分配，组内按绿视率档分层
s["is_gt"] = False
gt_n = {"白天常规": 80, "夜间": 30, "黄昏黎明": 30, "眩光": 30, "雨天": 30}
for k, n in gt_n.items():
    g = s[s.stratum == k]
    idx = g.groupby("gvi_bin", group_keys=False).apply(lambda x: x.sample(min(len(x), int(np.ceil(n * len(x) / len(g)))), random_state=rng)).index
    s.loc[idx[:n] if len(idx) > n else idx, "is_gt"] = True
s.to_csv(ROOT / "data/main_sample.csv", index=False, encoding="utf-8-sig")
print("样本量:", len(s), " 序列数:", s.sequence_id.nunique())
print(pd.crosstab(s.stratum, s.gvi_bin, margins=True))
print("真值子样本:", s.is_gt.sum()); print(pd.crosstab(s[s.is_gt].stratum, s[s.is_gt].gvi_bin, margins=True))
print("年份:", s.year.value_counts().sort_index().to_dict())
