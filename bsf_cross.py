# -*- coding: utf-8 -*-
"""《筆生花》回目全面核对。

三方资料：
  A. 《全文整理》正文 32 个「第N回　首联」行   —— 权威序 + 首联
  B. 《全文整理》卷首目录 32 个「第N回　联句」行 —— 权威联句
  C. 《機械校對版》正文实际内容

用 LCS（最长公共子序列）在机械校对版拼接文本上定位每个回目联句，
输出三方对照表，用于判定「标签缺失」与「标签错位」两类问题。
"""
import re, io, json
from collections import defaultdict

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s):
    return PUNCT.sub("", s)

def lcs_len(a, b):
    """a 短，b 长；返回 LCS 长度"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]

def main():
    full = io.open(FULL, encoding="utf-8").read().split("\n")
    fin = io.open(FINAL, encoding="utf-8").read().split("\n")

    # ---- A. 全文整理正文回目行 ----
    HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
    bodyA = {}
    for i, ln in enumerate(full):
        if i < 100: continue
        m = HL.match(ln.strip())
        if not m: continue
        d = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
        s = m.group(1)
        if s.isdigit(): n = int(s)
        elif s == '十': n = 10
        elif s.count('十') == 1:
            a, b = s.split('十'); n = (d.get(a,1) if a else 1)*10 + d.get(b,0)
        else: n = d.get(s, 0)
        if not (1 <= n <= 32) or n in bodyA: continue
        head = sp(ln.strip()[m.end():])
        nxt = ""
        for j in range(i+1, min(i+4, len(full))):
            if full[j].strip():
                nxt = sp(full[j].strip()); break
        bodyA[n] = dict(idx=i, head=head, nxt=nxt)

    # ---- B. 全文整理目录区 ----
    toc = {}
    for i, ln in enumerate(full[:100]):
        m = HL.match(ln.strip())
        if not m: continue
        s = m.group(1)
        d = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
        if s.isdigit(): n = int(s)
        elif s == '十': n = 10
        elif s.count('十') == 1:
            a, b = s.split('十'); n = (d.get(a,1) if a else 1)*10 + d.get(b,0)
        else: n = d.get(s, 0)
        if not (1 <= n <= 32): continue
        toc[n] = dict(idx=i, head=sp(ln.strip()[m.end():]))

    # ---- C. 机械校对版拼接文本 + 行索引 ----
    body_start = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))
    clines = [sp(ln) for ln in fin]
    joined = []
    lineof = []
    for i in range(body_start, len(fin)):
        for ch in clines[i]:
            joined.append(ch); lineof.append(i)
    joined = "".join(joined)
    print("正文拼接长度:", len(joined))

    # 倒排索引：字符 -> 在 joined 中的出现位置（只索引正文）
    inv = defaultdict(list)
    for pos, ch in enumerate(joined):
        inv[ch].append(pos)

    def locate(needle):
        """用倒排索引找候选窗口，再算 LCS。返回 (归一化分数, 行号, 窗口)"""
        if not needle: return None
        L = len(needle)
        need = set(needle)
        # 选最稀有的 2 个字做锚
        rare = sorted(need, key=lambda c: len(inv.get(c, ())))[:2]
        if not rare:
            return None
        cand = set()
        for c in rare:
            for p in inv.get(c, ()):
                for d in range(-L, L+1):
                    if 0 <= p+d < len(joined):
                        cand.add(p+d)
        best = None
        for st in cand:
            for w in (max(6, L-4), L, L+4):
                if st + w > len(joined): continue
                win = joined[st:st+w]
                s = lcs_len(needle, win)
                if best is None or s > best[0]:
                    best = (s, st, win)
        if best is None: return None
        sc, st, win = best
        return (sc/max(L,1), lineof[st], win)

    rows = []
    for n in range(1, 33):
        a = bodyA.get(n, {})
        b = toc.get(n, {})
        # 候选联句：正文首联、目录联句、正文次行
        cands = []
        if len(a.get('head','')) >= 6: cands.append(('A正文首联', a['head']))
        if len(b.get('head','')) >= 6: cands.append(('B目录联句', b['head']))
        if len(a.get('nxt','')) >= 6: cands.append(('A正文次行', a['nxt']))
        found = []
        for tag, txt in cands:
            r = locate(txt)
            if r:
                found.append((tag, round(r[0],3), r[1], r[2][:22]))
        found.sort(key=lambda x: -x[1])
        rows.append(dict(n=n, bodyA=a, tocB=b, found=found))
        best = found[0] if found else None
        print(f"第{n:>2}回  " + (" | ".join(f"{t}:{s:.2f}@{ln}" for t,s,ln,_ in found) or "无"))

    json.dump(rows, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_cross.json",
                            "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

if __name__ == "__main__":
    main()
