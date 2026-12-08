# -*- coding: utf-8 -*-
"""E-53 全书级质检：`grid` 固定「，」 → `grid_model`（模型 argmax 限「，/。」）的改动面。

════════════════════════════════════════════════════════════════════
背景：E-48b 反事实评测（116,526 段样本，按文件隔离选规则/验证集）定案
      R3 =「模型 argmax 且只在「，/。」两类里选」为最优兜底规则；
      生产端已改（`build_lhm_teng3.py --grid-punct model2`），
      E-52 已做 400 页 A/B（五项硬约束全过），本脚本做**全书级**验证。

★ 为什么要「反推 fixed 版」？
  fixed 版的 grid 段标点是**代码常量「，」**（与数据、模型无关），
  所以「由 model2 版审计表把 grid_model 段换回「，」」得到的 fixed 版
  与**真实 fixed 跑批**逐列逐段**完全一致**（已用 E-52 的 400 页双跑批验证：
  7,308 段、0 不一致列）⇒ **全书只需跑一遍 model2** 即可精确量化改动面。

★ 三类差异必须分开，否则会互相污染：
  ① **本次改动**：role=grid → grid_model 的段，其标点由「恒，」变为「模型定」
  ② **模型迭代历史差异**：role=model 的段，10-31 基线与当前代码的模型权重不同
     ⇒ 实测 400 页样本里 259/6,130 列（4.2%），**与本次改动无关**
  ③ 其它一切（文字 / 段数 / role 结构）必须**零变动**

★ 硬约束：
  ① 列数一致、位置键逐一对应
  ② 每列 **text（汉字流）逐字相同** ⇒ 文字零变动
  ③ 每列 **段数 nseg 一致**
  ④ **role 结构一致**：仅允许 `grid` → `grid_model`
  ⑤ 新标点只可能是「，」或「。」
  ⑥ ①类差异**只**出现在 grid→grid_model 的段上（其它 role 的标点变化
     只能属于②类历史差异，且必须可与①类严格区分）

★ 证据链（两条独立）：
  证据 A = 审计表逐列逐段比对（列级、含 role 与标点）
  证据 B = 正文逐行比对（行级、汉字流与句末标点）
"""
import argparse
import collections
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[\u4e00-\u9fff]")
KEY = ("file", "page", "line", "col")


def iter_audit(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            yield q


def load_audit(path):
    d = {}
    for q in iter_audit(path):
        d[(q[0], q[1], q[2], q[3])] = (int(q[5]), q[6], q[7], q[8])
    return d


def derive_fixed(puncts, roles):
    """由 model2 版反推 fixed 版：grid_model 段的标点换回「，」。"""
    ps = puncts.split("|")
    rs = roles.split("|")
    return "|".join("，" if r == "grid_model" else x for r, x in zip(rs, ps))


def cmp_audit(path_new, path_base, path_real_fixed=None):
    print("=" * 76)
    print("证据 A：审计表逐列逐段比对")
    print("=" *  76)
    print("  新版 %s" % os.path.basename(path_new))
    print("  基线 %s（非补字 · 当前代码同口径 · 10-31 模型权重）" % os.path.basename(path_base))

    new = load_audit(path_new)
    base = load_audit(path_base)
    print("  列数：新 %d   基线 %d" % (len(new), len(base)))

    only_new = set(new) - set(base)
    only_base = set(base) - set(new)
    print("  仅新版有的列 %d   仅基线有的列 %d  ⇒ %s"
          % (len(only_new), len(only_base),
             "键集一致 ✔" if not only_new and not only_base else "**键集不一致 ✘**"))

    # ── ① 文字零变动 + ③ 段数一致 + ④ role 结构 + ①类改动面 ──
    n_txt_diff = 0
    n_nseg_diff = 0
    n_role_struct_bad = 0
    n_new_punct_illegal = 0
    n_chg_grid = 0          # ①类：grid→grid_model 的标点变化
    n_chg_model = 0         # ②类：model 段的历史差异
    n_chg_other = 0         # ★ 不该有任何
    n_grid_seg = 0
    n_model_seg = 0
    trans_grid = collections.Counter()
    trans_model = collections.Counter()
    role_map = collections.Counter()
    n_seg_total = 0
    samp_txt = []
    samp_other = []
    samp_illegal = []

    for k, (nseg, pts, roles, txt) in new.items():
        if k not in base:
            continue
        b_nseg, b_pts, b_roles, b_txt = base[k]
        # ② 文字（整列汉字流）逐字相同
        if txt != b_txt:
            n_txt_diff += 1
            if len(samp_txt) < 8:
                samp_txt.append((k, b_txt, txt))
        # ③ 段数
        if nseg != b_nseg:
            n_nseg_diff += 1
            continue
        ps = pts.split("|")
        rs = roles.split("|")
        bps = b_pts.split("|")
        brs = b_roles.split("|")
        if len(ps) != len(bps) or len(rs) != len(brs):
            n_role_struct_bad += 1
            continue
        for r, p, br, bp in zip(rs, ps, brs, bps):
            n_seg_total += 1
            if r != br:
                role_map[(br, r)] += 1
                if br == "grid" and r != "grid_model":
                    n_role_struct_bad += 1
            if r == "grid_model":
                n_grid_seg += 1
            if r == "model":
                n_model_seg += 1
            # ⑤ 新标点只含「，/。」
            #   ★ 只检查**本次改动涉及的段**（role=grid_model）：
            #     `role=model` 的段本来就可能产出「？」/「！」（模型 4 类 argmax），
            #     那不是「违规」，而是既有行为。
            if r == "grid_model" and p not in ("，", "。"):
                n_new_punct_illegal += 1
                if len(samp_illegal) < 6:
                    samp_illegal.append((k, r, p))
            if p != bp:
                if br == "grid" and r == "grid_model":
                    n_chg_grid += 1
                    trans_grid[(bp, p)] += 1
                elif br == r == "model":
                    n_chg_model += 1
                    trans_model[(bp, p)] += 1
                else:
                    n_chg_other += 1
                    if len(samp_other) < 6:
                        samp_other.append((k, br, r, bp, p))

    print()
    print("  ── 硬约束 ──")
    print("  ② 文字（汉字流）不同的列：%d  ⇒ %s"
          % (n_txt_diff, "零变动 ✔" if n_txt_diff == 0 else "**有变动 ✘**"))
    for k, a, b in samp_txt:
        print("       %s 旧=%s" % (k, a[:36]))
        print("                新=%s" % b[:36])
    print("  ③ 段数不同的列：%d  ⇒ %s"
          % (n_nseg_diff, "一致 ✔" if n_nseg_diff == 0 else "**不一致 ✘**"))
    print("  ④ role 结构违例（grid→非 grid_model）：%d  ⇒ %s"
          % (n_role_struct_bad, "无 ✔" if n_role_struct_bad == 0 else "**有 ✘**"))
    for k, cnt in role_map.most_common():
        print("       role 变化 %-12s → %-12s %7d" % (k[0], k[1], cnt))
    print("  ⑤ 新标点含「，/。」以外的段：%d  ⇒ %s"
          % (n_new_punct_illegal,
             "合规 ✔" if n_new_punct_illegal == 0 else "**违规 ✘**"))
    for k, r, p in samp_illegal:
        print("       %s role=%s 新标点「%s」" % (k, r, p))
    print("  ⑥ ①类改动之外的其他标点变化：%d  ⇒ %s"
          % (n_chg_other, "零 ✔" if n_chg_other == 0 else "**非零 ✘**"))
    for k, br, r, bp, p in samp_other:
        print("       %s role %s→%s 「%s」→「%s」" % (k, br, r, bp, p))

    print()
    print("  ── 差异面分解 ──")
    print("  总段数 %d   （grid_model 段 %d · model 段 %d）"
          % (n_seg_total, n_grid_seg, n_model_seg))
    print("  ① 本次改动（grid → grid_model，标点真的变了）：%d 段" % n_chg_grid)
    for k, v in trans_grid.most_common():
        print("       「%s」→「%s」 %7d" % (k[0], k[1], v))
    print("     ⇒ grid_model 段中实际改变的比例：%.2f%%"
          % (100.0 * n_chg_grid / max(1, n_grid_seg)))
    print("  ② 模型迭代历史差异（role=model，基线模型权重不同）：%d 段（%.2f%% of model）"
          % (n_chg_model, 100.0 * n_chg_model / max(1, n_model_seg)))
    for k, v in trans_model.most_common(6):
        print("       「%s」→「%s」 %7d" % (k[0], k[1], v))

    ok = (n_txt_diff == 0 and n_nseg_diff == 0 and n_role_struct_bad == 0
          and n_new_punct_illegal == 0 and n_chg_other == 0
          and not only_new and not only_base)

    # ── 自洽性检验：反推的 fixed 版 vs 真实 fixed 跑批（若有） ──
    if path_real_fixed and os.path.exists(path_real_fixed):
        print()
        print("  ── 反推法自洽性检验（由新版反推 fixed vs 真实 fixed 跑批）──")
        print("     ★ 只比对 **grid_model 段**：反推法只对这类段有定义")
        print("       （`role=model` 的段不参与反推，且其预测会因**滑窗上下文**不同而变")
        print("        —— 400 页跑批与全书跑批在同一点的上下文不同 ⇒ 不可比）")
        real = load_audit(path_real_fixed)
        err = 0
        n_chk = 0
        n_col_chk = 0
        for k, (nseg, pts, roles, txt) in new.items():
            if k not in real:
                continue
            rroles = roles.split("|")
            rpts = pts.split("|")
            fpts = real[k][1].split("|")
            if len(rroles) != len(fpts):
                continue
            hit = False
            for r, p, fp in zip(rroles, rpts, fpts):
                if r != "grid_model":
                    continue
                hit = True
                n_chk += 1
                if fp != "，":
                    err += 1
            if hit:
                n_col_chk += 1
        print("     参与比对的列 %d   grid_model 段 %d   不一致 %d  ⇒ %s"
              % (n_col_chk, n_chk, err, "反推精确 ✔" if err == 0 else "**反推有偏 ✘**"))
        ok = ok and (err == 0)

    print()
    print("  ★ 证据 A 总判定：%s" % ("全部硬约束通过 ✔" if ok else "**有硬约束未过 ✘**"))
    return ok


def cmp_text(path_new, path_base):
    print()
    print("=" * 76)
    print("证据 B：正文逐行比对（行级 · 汉字流与句末标点）")
    print("=" * 76)
    with open(path_new, encoding="utf-8") as f:
        ln_new = [x.rstrip("\n") for x in f]
    with open(path_base, encoding="utf-8") as f:
        ln_base = [x.rstrip("\n") for x in f]
    print("  新 %s（%d 行）" % (os.path.basename(path_new), len(ln_new)))
    print("  基 %s（%d 行）" % (os.path.basename(path_base), len(ln_base)))
    if len(ln_new) != len(ln_base):
        print("  ✘ 行数不同，无法逐行对齐")
        return False
    n_han_diff = 0
    n_punct_diff = 0
    trans = collections.Counter()
    samples = []
    for i, (x, y) in enumerate(zip(ln_base, ln_new)):
        if x == y:
            continue
        if HAN.findall(x) != HAN.findall(y):
            n_han_diff += 1
            if len(samples) < 6:
                samples.append((i, "汉字流不同", x[:44], y[:44]))
            continue
        n_punct_diff += 1
        px = HAN.sub("", x)
        py = HAN.sub("", y)
        trans[(px[-1] if px else "", py[-1] if py else "")] += 1
        if len(samples) < 6:
            samples.append((i, "仅标点不同", x[:44], y[:44]))
    print("  汉字流不同的行：%d  ⇒ %s"
          % (n_han_diff, "零变动 ✔" if n_han_diff == 0 else "**有变动 ✘**"))
    print("  仅标点不同的行：%d" % n_punct_diff)
    print("  行末标点转换明细：")
    for k, v in trans.most_common():
        print("     「%s」→「%s」 %7d" % (k[0], k[1], v))
    for i, tag, x, y in samples:
        print("   #%-8d [%s] 旧=%s" % (i, tag, x))
        print("               新=%s" % y)
    ok = (n_han_diff == 0)
    print("  ★ 证据 B 总判定：%s" % ("文字零变动 ✔" if ok else "**文字有变动 ✘**"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-new",
                    default=os.path.join(BASE, "work", "teng3_v4_model2_audit.tsv"))
    ap.add_argument("--audit-base",
                    default=os.path.join(BASE, "work", "teng3_full_audit2.tsv"))
    ap.add_argument("--text-new",
                    default=os.path.join(BASE, "work", "teng3_v4_model2.txt"))
    ap.add_argument("--text-base",
                    default=os.path.join(BASE, "work", "teng3_v3_before_lastpunct.txt"))
    ap.add_argument("--real-fixed",
                    default=os.path.join(BASE, "work", "_ab_fixed.tsv"))
    ap.add_argument("--skip-text", action="store_true")
    args = ap.parse_args()

    ok_a = cmp_audit(args.audit_new, args.audit_base, args.real_fixed)
    ok_b = True
    if not args.skip_text:
        ok_b = cmp_text(args.text_new, args.text_base)
    print()
    print("=" * 76)
    print("★ E-53 全书级总判定：%s"
          % ("两条证据链一致，硬约束全部通过 ✔"
             if (ok_a and ok_b) else "**存在问题 ✘**"))
    print("=" * 76)
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    sys.exit(main())
