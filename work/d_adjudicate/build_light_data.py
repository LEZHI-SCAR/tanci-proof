"""
D-⑬：工作台数据瘦身（治「打开慢」）

问题实测（CDP 真浏览器）：
  · items.js 8.87MB + 其他 .js 共 12.6MB → 一次性 parse
  · 一次渲染 9,870 行 ⇒ 70,853 个 DOM 节点
  · DOMContentLoaded 1,328 ms
  对照实验：只渲染 500 行 ⇒ DCL 446 ms（快 3 倍）

本脚本产出：
  items_light.js   —— 列表渲染必需字段（1.88MB，原 8.87MB）
  details/dNN.js   —— 详情字段按 id 分 16 片（每片 ~317KB，按需加载）
  signal.js        —— 压缩后的可疑度（原因说明截短、读字精简）
  assignment.js    —— 不变（已是紧凑格式）

可推导、无需存储的字段（省 1.5MB）：
  zoom  ← zoom_all/z_%05d.png
  cell  ← crops/c_%06d.png
  strip ← crops/s_%06d.png
"""
import json, os, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp\work\d_adjudicate"
PACK = BASE
os.chdir(PACK)

# ── 1) 读 items.js ──
raw = open("items.js", encoding="utf-8").read()
items = json.loads(raw[raw.index("=") + 1:].rstrip().rstrip(";"))
print("源 items.js：%d 条，%.1f KB" % (len(items), len(raw.encode()) / 1024))

# ── 2) items_light.js（列表必需）──
LIST = ["id", "tier", "juan", "dc", "nc", "rec_pos", "kb_pos"]
light = json.dumps([{k: it.get(k) for k in LIST} for it in items],
                   ensure_ascii=False, separators=(",", ":"))
open("items_light.js", "w", encoding="utf-8").write("window.ITEMS_LIGHT=%s;" % light)
print("items_light.js  %.1f KB" % (len(light.encode()) / 1024))

# ── 3) details/ 分片（详情按需）──
DETAIL = ["id", "ctx_k", "ctx_z", "argmax", "margin", "model_verdict", "model_conf", "truth", "col"]
N = 16
maxid = max(it["id"] for it in items) + 1
size = (maxid + N - 1) // N
os.makedirs("details", exist_ok=True)
shards = collections.defaultdict(list)
for it in items:
    shards[it["id"] // size].append(it)
tot = 0
for i in range(N):
    part = shards.get(i, [])
    if not part:
        continue
    js = json.dumps([{k: it.get(k) for k in DETAIL} for it in part],
                    ensure_ascii=False, separators=(",", ":"))
    open("details/d%02d.js" % i, "w", encoding="utf-8").write("window.DETAILS_%02d=%s;" % (i, js))
    tot += len(js.encode())
print("details/ 16 片，合计 %.1f KB（按需加载，每次 ~%d KB）" % (tot / 1024, tot / 1024 / N))

# ── 4) signal.js 压缩 ──
raw = open("signal.js", encoding="utf-8").read()
sig = json.loads(raw[raw.index("=") + 1:].rstrip().rstrip(";"))
for k, v in sig.items():
    v["w"] = v.get("w", "")[:60]          # 原因说明截短
    v["r"] = v.get("r", "")[:40]          # 各模型读字精简
out = json.dumps(sig, ensure_ascii=False, separators=(",", ":"))
open("signal.js", "w", encoding="utf-8").write("window.SIGNAL=%s;" % out)
print("signal.js  %.1f KB → %.1f KB" % (len(raw.encode()) / 1024, len(out.encode()) / 1024))

print("\n★ 首屏加载量（新）:")
tot2 = 0
for f in ["items_light.js", "signal.js", "assignment.js", "llm_full.js",
          "judgment_seed.js", "third_char.js", "glyph_todo.js"]:
    if os.path.exists(f):
        k = os.path.getsize(f) / 1024
        tot2 += k
        print("   %-22s %7.0f KB" % (f, k))
print("   %-22s %7.0f KB（已省，由 id 推导）" % ("zoom_map.js", 0))
print("   ------------------------------")
print("   合计 %.0f KB（原 12,592 KB）" % tot2)
