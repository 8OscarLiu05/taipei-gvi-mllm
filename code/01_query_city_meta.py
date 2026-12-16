"""从 Global Streetscapes 远程 Parquet 中提取指定城市的元数据、情境标签、分割结果与感知得分。
数据来源: Hou et al. (2024) Global Streetscapes, https://huggingface.co/datasets/NUS-UAL/global-streetscapes (CC BY-SA 4.0)
用法: python code/01_query_city_meta.py Pudong Taipei Singapore
"""
import sys, duckdb
BASE = "https://huggingface.co/datasets/NUS-UAL/global-streetscapes/resolve/main/data/parquet/"
cities = sys.argv[1:] or ["Pudong"]
con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs;")
seg_cols = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{BASE}segmentation.parquet')").fetchall()]
print("segmentation 末尾字段:", seg_cols[-8:])
ids = ",".join("'" + c + "'" for c in cities)
con.sql(f"CREATE TABLE ids AS SELECT uuid, city, country FROM read_parquet('{BASE}simplemaps.parquet') WHERE city IN ({ids})")
print(con.sql("SELECT city, count(*) FROM ids GROUP BY city").fetchall())
def pull(t, cols="*"):
    return con.sql(f"SELECT {cols} FROM read_parquet('{BASE}{t}.parquet') WHERE uuid IN (SELECT uuid FROM ids)")
con.sql("CREATE TABLE meta AS SELECT * EXCLUDE (source, orig_id) FROM (" + pull('metadata_common_attributes').sql_query() + ")")
con.sql("CREATE TABLE ctx  AS SELECT * EXCLUDE (source, orig_id) FROM (" + pull('contextual').sql_query() + ")")
keep = [c for c in seg_cols if c in ("uuid","Vegetation","Sky","Terrain","Total","green_view_index","sky_view_index")]
con.sql("CREATE TABLE seg  AS " + pull('segmentation', ",".join('"'+c+'"' for c in keep)).sql_query())
con.sql("CREATE TABLE per  AS SELECT * EXCLUDE (source, orig_id) FROM (" + pull('perception').sql_query() + ")")
src = con.sql(f"SELECT uuid, source, orig_id FROM read_parquet('{BASE}contextual.parquet') WHERE uuid IN (SELECT uuid FROM ids)")
con.sql("CREATE TABLE src AS " + src.sql_query())
df = con.sql("""SELECT * FROM ids JOIN src USING(uuid) LEFT JOIN meta USING(uuid) LEFT JOIN ctx USING(uuid)
               LEFT JOIN seg USING(uuid) LEFT JOIN per USING(uuid)""").df()
out = "data_raw/city_meta_" + "_".join(cities) + ".csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
print("saved", out, df.shape)
