"""人工真值标注工具（网格计点法）。
原理：在每张图上均匀铺 24×16 = 384 个点，标注者把落在植被上的点涂成"乔灌木"或"草地"，
植被占比 = 被涂点数 / 384。这是街景绿视率研究中常用的人工测量方法（参见 Aikoh et al., 2023）。
标注时不显示任何模型结果或分割结果（盲标）。

用法: python code/08_annotate_server.py   然后用浏览器打开 http://localhost:8765
结果实时保存到 results/gt_annotations.jsonl，关掉再打开会从上次的进度继续。"""
import json, random, http.server, socketserver, pandas as pd
from common import ROOT

PORT = 8765
GT = pd.read_csv(ROOT / "data/main_sample.csv").query("is_gt").uuid.tolist()
random.Random(7).shuffle(GT)                       # 打乱顺序，避免按情境分组连续出现
OUT = ROOT / "results/gt_annotations.jsonl"; OUT.parent.mkdir(exist_ok=True)
HTML = (ROOT / "code/annotate.html").read_text(encoding="utf-8")

def done():
    if not OUT.exists(): return {}
    d = {}
    for l in OUT.open(encoding="utf-8"):
        r = json.loads(l); d[r["uuid"]] = r       # 同一张图多次保存时以最后一次为准
    return d

class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", len(b))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "code/annotate.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            d = done(); self.send(200, json.dumps({"order": GT, "done": d}), "application/json")
        elif self.path.startswith("/img/"):
            u = self.path[5:].split("?")[0]
            if u not in GT: return self.send(404, "not found", "text/plain")
            self.send(200, (ROOT / f"images/{u}.jpg").read_bytes(), "image/jpeg")
        else:
            self.send(404, "not found", "text/plain")
    def do_POST(self):
        if self.path != "/api/save": return self.send(404, "not found", "text/plain")
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if r.get("uuid") not in GT: return self.send(400, "bad uuid", "text/plain")
        with OUT.open("a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.send(200, "{}", "application/json")

socketserver.TCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H) as s:
    print(f"标注工具已启动：请用浏览器打开 http://localhost:{PORT}  （共 {len(GT)} 张，已完成 {len(done())} 张）", flush=True)
    s.serve_forever()
