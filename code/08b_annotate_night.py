"""夜间图片提亮后重新标注（网格计点法，规则与 08_annotate_server.py 相同）。
背景：第一次标注时，夜间暗处的树冠在显示器上几乎全黑，漏标较多。本工具只显示夜间组的全部人工参照图片（按情境标签选取，
不按差异大小挑选），用统一的伽马变换提亮：输出 = 255 ×（输入 / 255）^ 0.45。
盲标：不显示第一次的标注，也不显示任何模型或分割结果；顺序重新打乱。
结果写入新文件 results/gt_annotations_night_bright.jsonl，不改动 results/gt_annotations.jsonl。
用法: python code/08b_annotate_night.py   然后用浏览器打开 http://localhost:8766"""
import io, json, random, http.server, socketserver, numpy as np, pandas as pd
from PIL import Image
from common import ROOT

PORT, GAMMA = 8766, 0.45
s = pd.read_csv(ROOT / "data/main_sample.csv")
GT = s[s.is_gt & (s.stratum == "夜间")].uuid.tolist()
random.Random(16).shuffle(GT)
OUT = ROOT / "results/gt_annotations_night_bright.jsonl"
LUT = [round(255 * (i / 255) ** GAMMA) for i in range(256)] * 3
HTML = (ROOT / "code/annotate.html").read_text(encoding="utf-8").replace("绿视率人工标注（网格计点法）", "夜间图片提亮重标（网格计点法）")

def done():
    if not OUT.exists(): return {}
    return {r["uuid"]: r for r in map(json.loads, OUT.open(encoding="utf-8"))}      # 同一张图以最后一次保存为准

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/": self.send(200, HTML, "text/html; charset=utf-8")
        elif self.path == "/api/state": self.send(200, json.dumps({"order": GT, "done": done()}), "application/json")
        elif self.path.startswith("/img/") and self.path[5:].split("?")[0] in GT:
            buf = io.BytesIO()
            Image.open(ROOT / f"images/{self.path[5:].split('?')[0]}.jpg").convert("RGB").point(LUT).save(buf, "JPEG", quality=95)
            self.send(200, buf.getvalue(), "image/jpeg")
        else: self.send(404, "not found", "text/plain")
    def do_POST(self):
        if self.path != "/api/save": return self.send(404, "not found", "text/plain")
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if r.get("uuid") not in GT: return self.send(400, "bad uuid", "text/plain")
        r["gamma"] = GAMMA
        with OUT.open("a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.send(200, "{}", "application/json")

if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H) as srv:
        print(f"夜间重标工具已启动：http://localhost:{PORT}  （共 {len(GT)} 张，已完成 {len(done())} 张）", flush=True)
        srv.serve_forever()
