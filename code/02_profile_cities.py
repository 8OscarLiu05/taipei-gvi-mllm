"""概览候选城市街景的年份、情境标签分布与绿视率，用于选择研究区。"""
import pandas as pd
df = pd.read_csv("data_raw/city_meta_Pudong_Taipei_Singapore.csv")
for city, g in df.groupby("city"):
    print(f"\n===== {city}  n={len(g)}")
    print("年份:", g["year"].value_counts().sort_index().to_dict())
    print("来源:", g["source"].value_counts().to_dict())
    for c in ["lighting_condition","weather","quality","glare","view_direction","pano_status","platform"]:
        print(c, g[c].value_counts(dropna=False).to_dict())
    ok = g[(g.lighting_condition=="day")&(g.quality!="very poor")&(g.pano_status==False)]
    print("白天+画质非极差+非全景:", len(ok), " 序列数:", g["sequence_id"].nunique())
    print("GVI 描述:", g["green_view_index"].describe().round(3).to_dict())
    print("经纬度范围:", g.lat.min().round(3), g.lat.max().round(3), g.lon.min().round(3), g.lon.max().round(3))
