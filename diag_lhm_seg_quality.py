# -*- coding: utf-8 -*-
"""切分质量量化：段长 与 对应韵句长度 的差值分布 + 字符级 N-W 判读。

判读要点：
  · 段边界正确 ⇒ |段长 − 韵句长| ≈ 0（OCR 偶尔多字，允许 ±2）
  · 段边界偏晚 ⇒ 段明显长于韵句（多出来的字在前或后）
  · 段边界偏早 ⇒ 段明显短于韵句

用 N-W 对齐算「配对/错字/残字/缺字」，把边界偏移与真讹字分开。
"""
import argparse
import collections
import io
import json
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
import opencc

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="logs/seg_quality.txt")
a = ap.parse_args()

_d = json.load(open("work/lhm_teng_base3.json", encoding="utf-8"))
rows = load_rows(_d["pages"])
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")
HAN = re.compile(r"[\u4e00-\u9fff]")
rhan = ["".join(HAN.findall(_t2s.convert(r[0]))) for r in rows]

lm = np.load("work/lhm_align_page/line_map12mr.npz", allow_pickle=True)
v2row = lm["v2row"]
verses = load_v98_verses(verbose=False)
vtexts = [v[1] for v in verses]

sp = np.load("work/lhm_align_page/split_map.npz", allow_pickle=True)
s_ri = sp["spl_ri"].astype(np.int64)
s_off = sp["spl_off"].astype(np.int64)
s_v = sp["spl_v"].astype(np.int64)

order = np.lexsort((s_off[:, 0], s_ri))
s_ri2, s_off2, s_v2 = s_ri[order], s_off[order], s_v[order]
seg_idx = np.zeros(len(s_ri2), dtype=np.int64)
cur, k = -1, 0
for i in range(len(s_ri2)):
    if s_ri2[i] != cur:
        cur, k = s_ri2[i], 0
    seg_idx[i] = k
    k += 1


#  ★ 直接复用成品脚本里那份**已验证**的 N-W 实现
#    （自写版本曾因 F 表初值用 0 而非 -i/-j、回溯未区分 extra/miss
#      而得出「中位只配对 1 字」的假结论）
import re as _re
_src = io.open("lhm_make_product6.py", encoding="utf-8").read()
_m = _re.search(r"\ndef align_chars\(.*?\n(?=\ndef )", _src, _re.S)
_ns = {"np": np}
exec(_m.group(0), _ns)
align_chars = _ns["align_chars"]


def nw(x, y):
    """返回 (配对数, 错字数, 残字数, 缺字数)"""
    pairs, miss, wrong, extra = align_chars(x, y)
    return len(pairs), len(wrong), len(extra), len(miss)


diffs = []
tail = []
for i in range(len(s_ri2)):
    if seg_idx[i] < 1:
        continue
    v = int(s_v2[i])
    if v2row[v] >= 0 or v >= len(vtexts):
        continue
    ri = int(s_ri2[i])
    a0, a1 = int(s_off2[i][0]), int(s_off2[i][1])
    seg = rhan[ri][a0:a1]
    if not seg:
        continue
    B = vtexts[v]
    npair, nwrong, nextra, nmiss = nw(seg, B)
    diffs.append(len(seg) - len(B))
    tail.append((ri, int(seg_idx[i]), v, a0, a1, seg, B, npair, nwrong, nextra, nmiss))

dd = np.array(diffs)
print("切分非首段条目：%d" % len(dd))
print("\n段长 − 韵句长 的分布：")
for lo, hi, lab in [(-99, -3, "段短 >3 字（边界偏早）"),
                    (-3, -1, "段短 2 字"),
                    (-1, 0, "段短 1 字"),
                    (0, 1, "相等 ✓"),
                    (1, 2, "段长 1 字"),
                    (2, 4, "段长 2~3 字"),
                    (4, 99, "段长 >3 字（边界偏晚）")]:
    n = int(((dd >= lo) & (dd < hi)).sum())
    print("  %-26s %6d  (%.1f%%)" % (lab, n, 100.0 * n / max(1, len(dd))))

ok = int((dd == 0).sum())
near = int(((dd >= -2) & (dd <= 2)).sum())
print("\n段长 == 韵句长：%d (%.1f%%)；|差| ≤ 2：%d (%.1f%%)"
      % (ok, 100.0 * ok / len(dd), near, 100.0 * near / len(dd)))

npair = np.array([t[7] for t in tail])
nwrong = np.array([t[8] for t in tail])
nextra = np.array([t[9] for t in tail])
nmiss = np.array([t[10] for t in tail])
print("\n字符级 N-W（相对段长）：")
print("  配对  中位 %.1f  错字 中位 %.1f  残字 中位 %.1f  缺字 中位 %.1f"
      % (np.median(npair), np.median(nwrong), np.median(nextra), np.median(nmiss)))
print("  残字=0 的比例：%.1f%%   缺字=0 的比例：%.1f%%"
      % (100.0 * np.mean(nextra == 0), 100.0 * np.mean(nmiss == 0)))
print("  残字+缺字=0（段与韵句等长且逐字对应）：%.1f%%"
      % (100.0 * np.mean((nextra == 0) & (nmiss == 0) & (nwrong == 0))))

out = ["=" * 78, "切分质量量化", "=" * 78, ""]
out.append("段长−韵句长 分布：" + str(dict(sorted(collections.Counter(diffs).items()))))
out.append("段长==韵句长 %d/%d；|差|≤2 %d/%d" % (ok, len(dd), near, len(dd)))
out.append("")
out.append("【段长明显长于韵句（边界偏晚）样例】")
cnt = 0
for t in sorted(tail, key=lambda x: -(len(x[5]) - len(x[6]))):
    ri, si, v, a0, a1, seg, B, np_, nw_, ne_, nm_ = t
    if len(seg) - len(B) <= 3:
        break
    cnt += 1
    if cnt > 10:
        break
    out.append("行%-7d 段%d V%-7d 段(%d字)=%s 正(%d字)=%s" %
               (ri, si, v, len(seg), _s2t.convert(seg), len(B), _s2t.convert(B)))
out.append("")
out.append("【段长明显短于韵句（边界偏早）样例】")
cnt = 0
for t in sorted(tail, key=lambda x: (len(x[5]) - len(x[6]))):
    ri, si, v, a0, a1, seg, B, np_, nw_, ne_, nm_ = t
    if len(seg) - len(B) >= -2:
        break
    cnt += 1
    if cnt > 10:
        break
    out.append("行%-7d 段%d V%-7d 段(%d字)=%s 正(%d字)=%s" %
               (ri, si, v, len(seg), _s2t.convert(seg), len(B), _s2t.convert(B)))
with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n已写出 %s" % a.out)
