# -*- coding: utf-8 -*-
"""生成古筝风五声音阶背景音乐 loop（Karplus-Strong 拨弦合成，零素材零版权）。

输出 danci-atlas/assets/audio/bg_loop.wav（22050Hz mono 16bit ~24s）
"""
import numpy as np
import wave
import os

SR = 22050
OUT = r"D:\Program Files (x86)\WorkBuddyAI\danci-atlas\assets\audio\bg_loop.wav"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# D 宫五声（D E F# A B）
D4, E4, Fs4, A4, B4 = 293.66, 329.63, 369.99, 440.00, 493.88
A3, D3 = 220.00, 146.83

rng = np.random.default_rng(7)


def pluck(freq, dur, amp=0.5, damp=0.996):
    """Karplus-Strong 拨弦。"""
    n = int(SR * dur)
    period = int(SR / freq)
    buf = rng.uniform(-1, 1, period)
    out = np.empty(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = damp * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    env = np.exp(-np.arange(n) / (SR * 0.9))
    return out * env * amp


def place(canvas, snd, at):
    i = int(at * SR)
    j = min(len(canvas), i + len(snd))
    if i < len(canvas):
        canvas[i:j] += snd[:j - i]


LOOP = 24.0
canvas = np.zeros(int(SR * LOOP))
# 慢速琶音：每音约 1.2s，句尾留白，旋律骨架 D 宫
seq = [
    (0.0,  D4, .40), (1.1,  Fs4, .30), (2.3, A4, .34), (3.6, B4, .26),
    (4.8,  A4, .30), (6.2,  D3, .38),
    (7.6,  E4, .30), (8.8,  Fs4, .30), (10.0, A4, .36), (11.4, B4, .26),
    (12.6, A4, .30), (13.9, E4, .26),
    (15.2, D4, .40), (16.6, Fs4, .30), (17.8, A4, .34), (19.2, D3, .34),
    (20.6, A4, .26), (21.8, D4, .30),
]
for at, f, a in seq:
    place(canvas, pluck(f, 2.2, a), at)
# 低音衬底（每 6s 一次长拨）
for at in [0.0, 6.0, 12.0, 18.0]:
    place(canvas, pluck(D3 / 2, 4.0, 0.16, damp=0.998), at)
# 轻混响（两次延迟叠加）
for d, g in [(0.11, 0.22), (0.23, 0.12)]:
    canvas += g * np.roll(canvas, int(SR * d))
canvas /= max(1e-9, np.abs(canvas).max()) * 1.15
# 无缝 loop：把结尾 0.5s 与开头交叉淡化
xf = int(SR * 0.5)
fade = np.linspace(0, 1, xf)
head, tail = canvas[:xf].copy(), canvas[-xf:].copy()
canvas[-xf:] = tail * fade
canvas[:xf] = head * fade + tail * (1 - fade)

pcm = (np.clip(canvas, -1, 1) * 32767).astype(np.int16)
with wave.open(OUT, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("->", OUT, "%.1fs %.1fKB" % (LOOP, os.path.getsize(OUT) / 1024))
