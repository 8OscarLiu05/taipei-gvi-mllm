"""从台北街景中分层抽取试点样本（按光照 × 绿视率分层），用于试跑。
输出 data/pilot_sample.csv"""
import pandas as pd, pathlib
from common import ROOT
df = pd.read_csv(ROOT / "data_raw/city_meta_Pudong_Taipei_Singapore.csv")
tp = df[(df.city == "Taipei") & (df.source == "Mapillary") & (df.pano_status == False) & df.green_view_index.notna()].copy()
tp["gvi_bin"] = pd.cut(tp.green_view_index, [-0.01, 0.05, 0.15, 0.30, 1.0], labels=["很低", "低", "中", "高"])
# 试点：白天 4 档绿视率各 4 张 + 夜间 2 张 + 眩光 2 张 = 20 张
parts = [tp[(tp.lighting_condition == "day") & (tp.glare == False) & (tp.gvi_bin == b)].sample(4, random_state=1) for b in ["很低", "低", "中", "高"]]
parts += [tp[tp.lighting_condition == "night"].sample(2, random_state=1), tp[tp.glare == True].sample(2, random_state=1)]
s = pd.concat(parts)
(ROOT / "data").mkdir(exist_ok=True)
s.to_csv(ROOT / "data/pilot_sample.csv", index=False, encoding="utf-8-sig")
print(s[["uuid", "orig_id", "lighting_condition", "weather", "glare", "gvi_bin", "green_view_index"]].to_string())
