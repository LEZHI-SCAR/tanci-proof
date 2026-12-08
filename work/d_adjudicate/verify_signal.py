"""
D-⑫ 验证：可疑度评分是否真的有预测力？

★ 用**用户的人工判定**做检验（不是用模型的判定，避免循环论证）：
  标签：模型判定与用户判定**不一致** ⇒ 模型错 ⇒ 这条需要人工复核
  问题：高可疑度的条目，是否真的更容易是「模型判错」的？

方法：
  ① 只在「用户判过的 748 条」上评估（有标签）
  ② 按可疑度分档，统计每档的「模型错率」
  ③ 算 AUC（排序能力）与「只看 top-N」的命中率
"""
import csv, os, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")

sig = {}
for r in csv.DictReader(open(os.path.join(PACK, "signal.tsv"), encoding="utf-8"), delimiter="\t"):
    sig[int(r["id"])] = r

user = {}
for r in csv.DictReader(
        open("C:/Users/27968/Downloads/judgment_batch_2026-11-24.tsv",
             encoding="utf-8-sig"), delimiter="\t"):
    user[int(r["item_id"])] = r["choice"]

# 模型判定（取覆盖面最广的 FULL v3 + USER v5 合并）
model = {}
for f, key in ((os.path.join(PACK, "llm_runs", "FULL_glm-5.3-flash_zoom_v3.tsv"), "FULL"),
               (os.path.join(PACK, "llm_runs", "USER_glm-5.3-flash_zoom_v5.tsv"), "USERv5")):
    if not os.path.exists(f):
        continue
    for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
        iid = int(r["id"])
        if r.get("answer") in ("A", "B", "U"):
            model.setdefault(iid, (r["answer"], key))

# 有标签的集合：用户判过 且 模型判过
ev = [(i, user[i], model[i][0]) for i in user if i in model and i in sig]
print("★ 有标签（用户判过 且 模型判过）：%d 条" % len(ev))

rows = []
for iid, u, m in ev:
    wrong = (u != m)
    rows.append((int(sig[iid]["score"]), int(sig[iid]["id"]), u, m, wrong, sig[iid]["read_cat"]))
rows.sort(key=lambda x: -x[0])

n = len(rows)
nwrong = sum(1 for r in rows if r[4])
print("总体：模型错 %d / %d = %.1f%%\n" % (nwrong, n, 100 * nwrong / n))

# ── 分档 ──
print("可疑度分档 → 模型错率：")
bands = [(70, 999), (50, 69), (40, 49), (30, 39), (20, 29), (0, 19)]
for lo, hi in bands:
    s = [r for r in rows if lo <= r[0] <= hi]
    if not s:
        continue
    w = sum(1 for r in s if r[4])
    print("   %3d~%3d 分：%4d 条  错 %4d  错率 %5.1f%%" % (lo, hi, len(s), w, 100 * w / len(s)))

# ── AUC ──
pos = [r[0] for r in rows if r[4]]
neg = [r[0] for r in rows if not r[4]]
if pos and neg:
    # Mann-Whitney U
    import bisect
    neg_sorted = sorted(neg)
    # Mann-Whitney U：U = Σ_pos [#neg < p + 0.5·#neg == p]；AUC = U/(n_pos·n_neg)
    # ★ 不减 n(n-1)/2（那是「同一集合内排名」时的调整，用 neg 排序时不需要）
    u_stat = sum(bisect.bisect_left(neg_sorted, p) + 0.5 * (bisect.bisect_right(neg_sorted, p) - bisect.bisect_left(neg_sorted, p))
                 for p in pos)
    auc = u_stat / (len(pos) * len(neg))
    print("\n★ AUC（排序能力，1.0=完美，0.5=随机）= %.3f" % auc)

# ── top-N 命中率 ──
print("\n只看前 N 条（按可疑度降序），能覆盖多少「模型错」的条目：")
for k in (50, 100, 200, 300, 500):
    if k > n:
        break
    hit = sum(1 for r in rows[:k] if r[4])
    print("   top-%3d：含 %3d 条模型错（占全部错的 %5.1f%%），该批错率 %5.1f%%"
          % (k, hit, 100 * hit / max(1, nwrong), 100 * hit / k))

# ── 分层：读字类别 × 用户判定 ──
print("\n★ 分层交叉（读字类别 → 模型错率）：")
cat_stat = collections.defaultdict(lambda: [0, 0])
for r in rows:
    cat_stat[r[5]][0] += 1
    if r[4]:
        cat_stat[r[5]][1] += 1
for c, (tot, w) in sorted(cat_stat.items()):
    print("   read=%-6s %4d 条  模型错 %4d (%.1f%%)" % (c, tot, w, 100 * w / max(1, tot)))
