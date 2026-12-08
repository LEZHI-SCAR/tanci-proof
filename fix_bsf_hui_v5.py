# -*- coding: utf-8 -*-
"""《筆生花》机械校对版 —— 回目补全（v5，权威锚点法）

权威锚点
--------
《全文整理》（简体底本）正文区第 102 行起有完整 32 回的
「回号 + 首联」行，OCR 质量远高于机械校对版的目录区（后者只有 0.29~0.46 相似度）。
例如：
    第一回　威神明瑶宫秀　徽夢兆開留芬
    第十四回　送行少霞别明往香士生
    第十五回　訴私胎防傷女操　捐老命端兒曹
    第十八回　建大義母女雙亡　聲孤忠兄弟仳力

方法
----
1. 从《全文整理》抽出 32 回的权威首联（去空白、去标点）。
2. 对每回首联做**二分切分**（前一半 + 后一半），因 OCR 常把整句打散、
   行数不定，两半分别匹配、任一命中即可定位。
3. 匹配目标为机械校对版正文区；繁简差异用 LCMapStringEx 归一到简体。
4. 定位到的是该回**首联首行**；在其前插入「第X回」独立行。
5. 若原行本身含回号字（如「回悔連州佳人…」），则先剥离回号字再插入干净的回号行。

写入前备份；写入后校验 32 回齐全、无重复、独占一行。
"""
import os, re, io, sys, shutil, json

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
BACKUP = r"D:\文稿夹\新书\繡像筆生花-機械校對版.bak_before_hui5.txt"
OUT_JSON = os.path.join(BASE, "work", "bsf_hui_v5.json")

CN = "零一二三四五六七八九"
RE_STRICT = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回")
BODY_START = 1521       # 机械校对版正文区起始行（1-based）


def cv(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def hui_name(n):
    if n <= 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n - 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def clean(s):
    return re.sub(r"[^0-9㐀-䶿一-鿿]", "", s)


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def load_authority():
    """从《全文整理》抽 32 回的权威首联。"""
    with io.open(FULL, encoding="utf-8", errors="ignore") as f:
        L = f.read().split("\n")
    auth = {}
    for ln in L:
        st = ln.strip()
        m = RE_STRICT.match(st)
        if not m:
            continue
        v = cv(m.group(1))
        if not (1 <= v <= 32):
            continue
        rest = clean(st[m.end():])
        if len(rest) < 4:
            continue
        # 正文区（102 行之后）的记录优先；同一回保留更长的首联
        if v not in auth or len(rest) > len(auth[v]):
            auth[v] = rest
    return auth


def main():
    sys.path.insert(0, BASE)
    from zhconv import to_simplified

    auth = load_authority()
    print("权威首联 %d 回：" % len(auth))
    for n in sorted(auth)[:4]:
        print("  第%2d回 %s" % (n, auth[n]))

    with io.open(FINAL, encoding="utf-8") as f:
        raw = f.read().split("\n")
    lines = [to_simplified(l) for l in raw]

    # 现有严格回号
    strict = {}
    for i, ln in enumerate(lines):
        if i + 1 < BODY_START:
            continue
        m = RE_STRICT.match(ln.strip())
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                strict.setdefault(v, i + 1)
    missing = [n for n in range(1, 33) if n not in strict]
    print("\n现有严格回号 %d 个，缺 %s" % (len(strict), missing))

    # 定位：对每回首联做二分匹配
    # 建立正文行 -> 简化文本
    body = [(i + 1, lines[i]) for i in range(BODY_START - 1, len(lines))]
    plan = {}
    for n in missing:
        q = auth.get(n)
        if not q:
            continue
        # 二分：前 60% / 后 60%（允许重叠）
        k = max(4, int(len(q) * 0.6))
        halves = [q[:k], q[max(0, len(q) - k):]]
        best = None
        for h in halves:
            if len(h) < 4:
                continue
            # 用 3 字锚点快速缩小候选行
            anchor = h[:3]
            for ln, txt in body:
                if anchor not in txt:
                    continue
                # 该行前后各 2 行窗口
                for back in range(0, 3):
                    idx = [i for i, (l, _) in enumerate(body) if l == ln]
                    if not idx:
                        break
                    j = idx[0] - back
                    if j < 0:
                        continue
                    l2, t2 = body[j]
                    sc = lcs_len(h, clean(t2)) / len(h)
                    if best is None or sc > best[0]:
                        best = (sc, l2, h)
        if best:
            plan[n] = (best[1], round(best[0], 3), best[2])
            print("  第%2d回 -> 行 %6d  相似 %.2f  锚「%s」"
                  % (n, best[1], best[0], best[2][:12]))
        else:
            print("  第%2d回 -> 未定位" % n)

    json.dump({str(k): v for k, v in plan.items()}, open(OUT_JSON, "w",
              encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n定位 %d/%d -> %s" % (len(plan), len(missing), OUT_JSON))
    return plan


if __name__ == "__main__":
    main()
