# -*- coding: utf-8 -*-
"""**1998 韵句切分器（带标记版）** —— 供外部基准校验使用。

════════════════════════════════════════════════════════════════════
为什么不能直接用 `load_v98_verses`
════════════════════════════════════════════════════════════════════
`lhm_align_line.load_v98_verses` 在切完句后会**补标点**：

    # **1998 版每行末尾的韵句没有标点**（换行处断了），
    # 按弹词联体例补：联内上句「，」、下句「。」。
    for ci in range(0, len(chunk) - 1, 2):
        if not chunk[ci][1]:  chunk[ci]   = (chunk[ci][0], "，")
        if not chunk[ci+1][1]: chunk[ci+1] = (chunk[ci+1][0], "。")

⇒ 返回的标点里混进了**「联体例」这个先验**。
而 v3 的联配对判据**恰恰也是联体例**（上句「，」、下句「。」）⇒
拿它当基准评判 v3 = **循环论证**。

本模块提供**干净基准**：
  * `punct_file` —— 文件里**真实存在**的标点（行末韵句为空串）；
  * `is_line_last` —— 该韵句是否是所在排印行的最后一句（其标点由排印行切分
    决定，可能是排印产物 ⇒ 不可作基准）；
  * 与 `load_v98_verses` **索引一一对应**（同样的文件顺序、同样的切分逻辑），
    所以可以直接用 v 号互查。

用法：
    from lhm_v98_marked import load_v98_verses_marked
"""
import os
import re
import glob

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")
HAN = re.compile(r"[一-鿿]")
PUNCT = "，。？！；：、"      # ⚠️ 必须与 lhm_align_line.PUNCT **完全一致**，
                            #    漏掉「、」会导致含顿号的行不被切开 ⇒ 后面全部索引错位


def load_v98_verses_marked(vols_dir=None, verbose=False):
    """-> [ (vol, text, punct_file, is_line_last, line_idx, seg_idx) ]

    切分逻辑与 `lhm_align_line.load_v98_verses` **完全一致**（保证索引一一对应），
    唯一区别：**不补标点**，另记 `punct_file` / `is_line_last`。
    """
    vols_dir = vols_dir or VOLS
    files = sorted(glob.glob(os.path.join(vols_dir, "v*.txt")))
    out = []
    for p in files:
        v = int(re.search(r"v(\d+)\.txt$", p).group(1))
        raw = open(p, encoding="utf-8", errors="replace").read()
        for li, line in enumerate(raw.split("\n")):
            chars = []
            marks = []
            for ch in line:
                if HAN.match(ch):
                    chars.append(ch)
                elif ch in PUNCT:
                    marks.append((len(chars), ch))
            n = len(chars)
            if n == 0:
                continue
            cuts = []
            if len(marks) >= 2:
                pos = [m[0] for m in marks]
                seg = [pos[0]] + [pos[i] - pos[i - 1] for i in range(1, len(pos))]
                if max(seg) - min(seg) <= 2 and 5 <= min(seg) <= 9:
                    cuts = list(pos)
            if not cuts:
                k = max(1, int(round(n / 7.0)))
                base = n // k
                rem = n % k
                cuts = []
                acc = 0
                for i in range(k):
                    acc += base + (1 if i < rem else 0)
                    cuts.append(acc)
            start = 0
            chunk = []
            for ci, end in enumerate(cuts):
                if end <= start or end > n:
                    break
                txt = "".join(chars[start:end])
                pu = ""
                for mpos, mch in marks:
                    if mpos == end:
                        pu = mch
                chunk.append((txt, pu, end == n))
                start = end
            if start < n:
                chunk.append(("".join(chars[start:]), "", False))
            for si, (txt, pu, is_last) in enumerate(chunk):
                out.append((v, txt, pu, is_last, li, si))
    if verbose:
        n_file = sum(1 for r in out if r[2])
        n_last = sum(1 for r in out if r[3])
        print("  1998 韵句 %d 条：文件内有标点 %d（%.1f%%），行末韵句 %d（%.1f%%）"
              % (len(out), n_file, 100.0 * n_file / len(out),
                 n_last, 100.0 * n_last / len(out)))
    return out


if __name__ == "__main__":
    load_v98_verses_marked(verbose=True)
