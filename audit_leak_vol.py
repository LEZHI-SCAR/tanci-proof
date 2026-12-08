# -*- coding: utf-8 -*-
"""卷级泄漏精确判定（统一简体口径）。

为什么上一版审计会误判
----------------------
`audit_eval_leak.py` 用「40 字窗口完全一致」做重叠检测，但
**两边的字形口径不同**：

  * 韵句源 lhm_yunju_v98 / lhm_yunju_jj 在构建时做了 opencc **s2t**
    （build_lhm_yunju.build_v98 / build_jj：`raw = s2t(read(fp))`）
  * 评测集 evalA_jj / evalB_98 来自原始 txt（**简体**）

所以同一个卷的字，在两边长得不一样 -> 窗口匹配必然 0% ->
**误判为「无泄漏」**。这是上一轮审计最大的漏洞。

本脚本改为：
  1. 全部文本统一转**简体**（t2s）
  2. 对 evalA_jj / evalB_98：把 test 段的每一段拿去
     **逐卷**做子串查找，报告「命中了哪一卷」「该卷是否在训练源里」
  3. 对 evalF_simp / evalF_trad：与再生缘精校源做段落级比对

判定标准（按体例区分）：
  * **同卷泄漏**：评测段落在训练源含有的同一卷里 -> 绝对值不可信
  * **同书异段**：同一本书但不同卷/段 -> 可作泛化结论（弱）
  * **无重叠**：完全不相干 -> 可作泛化结论（强）
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import collections

BASE = _cfg.BASE
NEWBOOK = _cfg.NEWBOOK
HAN = re.compile(r"[一-鿿]")
RE_JUAN = re.compile(r"^\s*第([一二三四五六七八九十百零]+)卷\s*$")

try:
    import opencc
    _t2s = opencc.OpenCC("t2s")
except Exception:
    _t2s = None


def t2s(s):
    return _t2s.convert(s) if _t2s else s


def han(s):
    return "".join(HAN.findall(s))


def cn2int(s):
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


# ---------------------------------------------------------------- 1998 版卷
def v98_volumes():
    out = {}
    for p in sorted(glob.glob(os.path.join(BASE, "work", "lhm_v98_vols", "v*.txt"))):
        v = int(re.search(r"v(\d+)\.txt$", p).group(1))
        out[v] = han(t2s(open(p, encoding="utf-8", errors="ignore").read()))
    return out


# ---------------------------------------------------------------- 晋江版卷
def jj_volumes():
    out = {}
    for p in sorted(glob.glob(os.path.join(NEWBOOK, "榴花梦晋江版", "*.txt"))):
        m = re.match(r"^\d+_第([一二三四五六七八九十百零]+)卷\.txt$",
                     os.path.basename(p))
        if not m:
            continue
        out[cn2int(m.group(1))] = han(t2s(open(p, encoding="utf-8",
                                              errors="ignore").read()))
    return out


def load_eval_text(name):
    """取评测集 test 段的字符流（简体口径）。"""
    p = os.path.join(BASE, "work", name + ".npz")
    if not os.path.exists(p):
        return None
    import numpy as np
    d = np.load(p, allow_pickle=True)
    if "chars" in d.files:
        txt = "".join(str(x) for x in d["chars"].tolist())
    else:
        vp = p + ".vocab.json"
        if not os.path.exists(vp):
            return None
        v = json.load(open(vp, encoding="utf-8"))
        inv = {i: c for c, i in v.items()}
        txt = "".join(inv.get(int(i), "\n") for i in d["test_x"])
    return han(t2s(txt))


def locate_in_vols(test_simp, vols, win=30, step=200):
    """把 test 段逐窗在每个卷里查找，返回 {卷号: 命中窗数}。"""
    res = collections.Counter()
    probes = []
    for k in range(0, max(1, len(test_simp) - win), step):
        p = test_simp[k:k + win]
        if len(p) < win:
            break
        probes.append(p)
    for v, txt in vols.items():
        c = 0
        for pr in probes:
            if pr in txt:
                c += 1
        if c:
            res[v] = c
    return res, len(probes)


def main():
    print("=" * 78)
    print("卷级泄漏精确判定（统一简体口径）")
    print("=" * 78)

    v98 = v98_volumes()
    jj = jj_volumes()
    print("1998 版 %d 卷，晋江版 %d 卷（均已转简体）" % (len(v98), len(jj)))

    # ---- 训练源含哪些卷 ----
    # 韵句源 jj 的构建：build_lhm_yunju.build_jj 遍历 榴花梦晋江版/*.txt
    #   且要求 "卷" in 文件名 —— 即全部 125 卷（不含 001 序 / 002 自序 / 目录）
    # 韵句源 v98 的构建：遍历 work/lhm_v98_vols/v*.txt —— 全部 360 卷
    train_vols = {"v98": set(v98.keys()), "jj": set(jj.keys())}
    print("训练源含卷: v98=%d 卷, jj=%d 卷" % (len(train_vols["v98"]),
                                              len(train_vols["jj"])))

    verdicts = {}

    # ---- evalA_jj ----
    print("\n" + "-" * 78)
    print("evalA_jj（晋江版）")
    print("-" * 78)
    t = load_eval_text("evalA_jj")
    if t:
        hits, nprobe = locate_in_vols(t, jj)
        print("  test 段 %d 字，探针 %d 个（30 字窗，步长 200）" % (len(t), nprobe))
        if hits:
            print("  命中卷: %s" % dict(sorted(hits.items())))
            same = [v for v in hits if v in train_vols["jj"]]
            print("  其中在训练源里的卷: %s" % sorted(same))
            verdicts["evalA_jj"] = ("同卷泄漏" if same else "同书异段",
                                    sorted(same))
        else:
            print("  未命中任何卷")
            verdicts["evalA_jj"] = ("无重叠", [])

    # ---- evalB_98 ----
    print("\n" + "-" * 78)
    print("evalB_98（1998 版）")
    print("-" * 78)
    t = load_eval_text("evalB_98")
    if t:
        hits, nprobe = locate_in_vols(t, v98)
        print("  test 段 %d 字，探针 %d 个（30 字窗，步长 200）" % (len(t), nprobe))
        if hits:
            print("  命中卷: %s" % dict(sorted(hits.items())))
            same = [v for v in hits if v in train_vols["v98"]]
            print("  其中在训练源里的卷: %s" % sorted(same))
            verdicts["evalB_98"] = ("同卷泄漏" if same else "同书异段",
                                    sorted(same))
        else:
            print("  未命中任何卷")
            verdicts["evalB_98"] = ("无重叠", [])

    # ---- evalD / evalE / evalF ----
    print("\n" + "-" * 78)
    print("其余评测集与训练源的段落级比对（简体口径）")
    print("-" * 78)
    # 训练源文本
    import numpy as np
    def npz_train_text(path, vp):
        if not os.path.exists(path) or not os.path.exists(vp):
            return None
        v = json.load(open(vp, encoding="utf-8"))
        inv = {i: c for c, i in v.items()}
        d = np.load(path, allow_pickle=True)
        key = "train_x" if "train_x" in d.files else "x"
        return han(t2s("".join(inv.get(int(i), "") for i in d[key])))

    srcs = {
        "韵句_v98": npz_train_text(
            os.path.join(BASE, "work", "lhm_yunju_v98.npz"),
            os.path.join(BASE, "work", "lhm_yunju_v98.vocab.json")),
        "韵句_jj": npz_train_text(
            os.path.join(BASE, "work", "lhm_yunju_jj.npz"),
            os.path.join(BASE, "work", "lhm_yunju_jj.vocab.json")),
        "再生缘精校": npz_train_text(
            os.path.join(BASE, "work", "zyy_chen_trad.npz"),
            os.path.join(BASE, "work", "zyy_chen_trad.vocab.json")),
        "pdata6": npz_train_text(
            os.path.join(BASE, "pdata6", "train.npz"),
            os.path.join(BASE, "pdata6", "vocab.json")),
    }
    for ev in ("evalD_consistent", "evalE_gold", "evalF_simp", "evalF_trad"):
        t = load_eval_text(ev)
        if not t:
            continue
        print("\n  [%s] %d 字" % (ev, len(t)))
        rows = []
        for k, st in srcs.items():
            if not st:
                continue
            hits, nprobe = locate_in_vols(t, {"0": st})
            c = hits.get(0, 0)
            rows.append((c / max(1, nprobe), k, c, nprobe))
        rows.sort(reverse=True)
        for r, k, c, nprobe in rows:
            if r > 0.02:
                print("     %-12s 重叠 %5.1f%%  (%d/%d 探针)" % (k, r * 100, c, nprobe))
        if not any(r > 0.02 for r, _, _, _ in rows):
            print("     (与所有训练源无重叠)")
            verdicts[ev] = ("无重叠", [])

    # ---- 汇总 ----
    print("\n" + "=" * 78)
    print("最终判定")
    print("=" * 78)
    for ev, (tag, vols) in verdicts.items():
        if tag == "同卷泄漏":
            print("  %-18s ❌ %s：卷 %s 已在训练源中" % (ev, tag, vols))
            print("       => 绝对值不可信，只能做模型间相对比较")
        elif tag == "同书异段":
            print("  %-18s ⚠️ %s：同书但不同卷/段" % (ev, tag))
        else:
            print("  %-18s ✅ 无重叠：可作泛化结论" % ev)

    with open(os.path.join(BASE, "work", "leak_audit_vol.json"), "w",
              encoding="utf-8") as f:
        json.dump(verdicts, f, ensure_ascii=False, indent=1)
    print("\n-> work/leak_audit_vol.json")


if __name__ == "__main__":
    main()
