/* ═══ ocr.js：瀏覽器現場辨識（onnxruntime-web + PP-OCRv4 det/rec）═══

架構（v2，經過十輪實測迭代）：
  det 只當「哪裡有字」的錨點；幾何全部用投影：
  橫排頁 → det 框直接裁行 rec；
  豎排頁 → 每個 det 框在其行帶內做 x 投影取整列、y 投影切字格，
           每格做產線同款 glyph 預處理（緊裁 + h48 + 白底襯線）後逐字 rec。
  CTC 解碼 [B,L,C]；字典需去 \r。
  注意：全 WASM 本地推理，首載模型約 15MB，速度較慢屬預期。 */
window.LiveOCR = (function () {
  const MODELS = {
    det: "assets/models/ch_PP-OCRv4_det_infer.onnx",
    rec: "assets/models/ch_PP-OCRv4_rec_infer.onnx",
    dict: "assets/models/dict.txt",
  };
  let detSess = null, recSess = null, chars = null, loading = false;

  const status = s => { document.getElementById("ocr-status").textContent = s; };
  const prog = f => {
    const el = document.getElementById("ocr-progress");
    el.style.display = f >= 0 ? "block" : "none";
    el.firstElementChild.style.width = Math.round(f * 100) + "%";
  };

  async function ensure() {
    if (detSess) return;
    if (loading) return;
    loading = true;
    ort.env.wasm.numThreads = 1;   // 多线程 WASM 实测数值异常，先单线程
    ort.env.wasm.wasmPaths = "assets/ort/";   // 本地内置，断网可用
    status("載入檢測模型（~4.7MB）…"); prog(0.1);
    detSess = await ort.InferenceSession.create(MODELS.det,
      { executionProviders: ["wasm"] });
    status("載入識別模型（~10.8MB）…"); prog(0.5);
    recSess = await ort.InferenceSession.create(MODELS.rec,
      { executionProviders: ["wasm"] });
    status("載入字典…"); prog(0.9);
    const dlines = (await (await fetch(MODELS.dict)).text())
      .split("\n").map(s2 => s2.replace(/\r/g, "")).filter(s2 => s2.length);
    chars = ["blank"].concat(dlines, [" "]);   // ★ 必须用 concat：+ 会把数组拼成字符串
    prog(1); status("模型就緒。"); setTimeout(() => prog(-1), 600);
    loading = false;
  }

  function fileToCanvas(file, maxSide) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const cv = document.createElement("canvas");
        cv.width = Math.round(img.width * scale);
        cv.height = Math.round(img.height * scale);
        cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
        resolve({ cv, natW: img.width, natH: img.height });
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }

  function detPreprocess(cv) {
    const scale = Math.min(960 / cv.width, 960 / cv.height, 1);
    const w = Math.max(32, Math.round(cv.width * scale / 32) * 32);
    const h = Math.max(32, Math.round(cv.height * scale / 32) * 32);
    const c2 = document.createElement("canvas");
    c2.width = w; c2.height = h;
    c2.getContext("2d").drawImage(cv, 0, 0, w, h);
    const d = c2.getContext("2d").getImageData(0, 0, w, h).data;
    const blob = new Float32Array(3 * w * h);
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    for (let i = 0, p = 0; i < w * h; i++, p += 4) {
      blob[i] = (d[p] / 255 - mean[0]) / std[0];
      blob[w * h + i] = (d[p + 1] / 255 - mean[1]) / std[1];
      blob[2 * w * h + i] = (d[p + 2] / 255 - mean[2]) / std[2];
    }
    return { blob, w, h, scale: w / cv.width };
  }

  // 各向异性膨胀：rx 沿 x、ry 沿 y（横排页 rx>ry 保行距；竖排页相反）
  function dilate(mask, w, h, rx, ry) {
    const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dx = -rx; dx <= rx && !v; dx++) {
        const xx = x + dx;
        if (xx >= 0 && xx < w && mask[y * w + xx]) v = 1;
      }
      tmp[y * w + x] = v;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -ry; dy <= ry && !v; dy++) {
        const yy = y + dy;
        if (yy >= 0 && yy < h && tmp[yy * w + x]) v = 1;
      }
      out[y * w + x] = v;
    }
    return out;
  }

  function dbBoxes(prob, w, h, thr = 0.3, rx = 6, ry = 6) {
    let mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) mask[i] = prob[i] > thr ? 1 : 0;
    mask = dilate(mask, w, h, rx, ry);
    const seen = new Uint8Array(w * h);
    const stack = new Int32Array(w * h);
    const boxes = [];
    for (let s = 0; s < w * h; s++) {
      if (!mask[s] || seen[s]) continue;
      let sp = 0;
      stack[sp++] = s; seen[s] = 1;
      let x0 = w, x1 = 0, y0 = h, y1 = 0, cnt = 0;
      while (sp) {
        const p = stack[--sp];
        const px = p % w, py = (p / w) | 0;
        cnt++;
        if (px < x0) x0 = px; if (px > x1) x1 = px;
        if (py < y0) y0 = py; if (py > y1) y1 = py;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const nx = px + dx, ny = py + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          if (mask[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
        }
      }
      if (x1 - x0 > 18 && y1 - y0 > 5)
        boxes.push({ x0, y0, x1, y1 });
    }
    return boxes;
  }

  // ── Otsu 閾值（直方圖 256 級）──
  function otsu(hist, total) {
    let sum = 0;
    for (let i = 0; i < 256; i++) sum += i * hist[i];
    let sumB = 0, wB = 0, best = 0, thr = 128;
    for (let i = 0; i < 256; i++) {
      wB += hist[i];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += i * hist[i];
      const mB = sumB / wB, mF = (sum - sumB) / wF;
      const v = wB * wF * (mB - mF) * (mB - mF);
      if (v > best) { best = v; thr = i; }
    }
    return thr;
  }
  function otsu1D(vals) {
    // 投影值 → 直方圖（32 桶）→ Otsu 分「列/隙」
    let mx = 0;
    for (const v of vals) if (v > mx) mx = v;
    if (mx <= 0) return 1;
    const B = 32, hist = new Array(B).fill(0);
    for (const v of vals) hist[Math.min(B - 1, (v / mx * B) | 0)]++;
    const t = otsu(hist, vals.length);
    return Math.max(1, (t / B) * mx * 0.6);
  }

  // ── 全頁灰度（一次計算，各投影複用）+ Otsu 墨閾值 ──
  function pageGray(cv) {
    const w = cv.width, h = cv.height;
    const d = cv.getContext("2d").getImageData(0, 0, w, h).data;
    const g = new Uint8Array(w * h);
    const hist = new Array(256).fill(0);
    for (let i = 0, p = 0; i < g.length; i++, p += 4) {
      const gr = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
      g[i] = gr;
      hist[gr]++;
    }
    // 墨閾值：固定 150（Otsu 会被粗黑版框带偏，实测回退）
    return { g, w, h, ink: 150 };
  }

  // ── 豎排頁：整頁豎投影切列（產線 find_columns 同思路）──
  function pageColumns(pg, y0v, y1v) {
    const { g, w, ink } = pg;
    const proj = new Float32Array(w);
    for (let y = y0v; y < y1v; y++)
      for (let x = 0; x < w; x++)
        if (g[y * w + x] < ink) proj[x]++;
    const sm = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let dx = -4; dx <= 4; dx++) {
        const xx = x + dx;
        if (xx >= 0 && xx < w) { s += proj[xx]; n++; }
      }
      sm[x] = s / n;
    }
    let mx = 0;
    for (let x = 0; x < w; x++) if (sm[x] > mx) mx = sm[x];
    const thr = Math.max(3, mx * 0.08);
    const runs = [];
    let inR = false, s0 = 0;
    for (let x = 0; x < w; x++) {
      if (sm[x] >= thr && !inR) { inR = true; s0 = x; }
      else if (sm[x] < thr && inR) {
        inR = false;
        if (x - s0 >= 30) runs.push([s0, x]);
      }
    }
    if (inR && w - s0 >= 30) runs.push([s0, w]);
    const merged = [];
    for (const r of runs) {
      if (merged.length && r[0] - merged[merged.length - 1][1] < 10)
        merged[merged.length - 1][1] = r[1];
      else merged.push(r);
    }
    return merged;
  }

  // 行帶內 x 投影 → 取包含 cx 的連續墨水段（= 整列範圍）
  function colRange(pg, y0, y1, cx) {
    const { g, w } = pg;
    const proj = new Float32Array(w);
    for (let y = y0; y < y1; y++)
      for (let x = 0; x < w; x++)
        if (g[y * w + x] < pg.ink) proj[x]++;
    const sm = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let dx = -3; dx <= 3; dx++) {
        const xx = x + dx;
        if (xx >= 0 && xx < w) { s += proj[xx]; n++; }
      }
      sm[x] = s / n;
    }
    if (cx < 0 || cx >= w || sm[cx] < 2) return null;
    // 局部自适应：以锚点自身值為基準，跌到 25% 即出列
    const thr = Math.max(2, sm[cx] * 0.25);
    let a = cx, b = cx;
    while (a > 0 && sm[a - 1] >= thr) a--;
    while (b < w - 1 && sm[b + 1] >= thr) b++;
    if (b - a < 24) return null;
    return [a, b];
  }

  // 列內 y 投影 → 字格區間
  function rowCells(pg, xa, xb, y0, y1) {
    const { g, w } = pg;
    const cells = [];
    let inG = false, s0 = 0;
    for (let y = y0; y < y1; y++) {
      let ink = 0;
      for (let x = xa; x < xb; x++) if (g[y * w + x] < pg.ink) ink++;
      const on = ink >= Math.max(1, (xb - xa) * 0.03);
      if (on && !inG) { inG = true; s0 = y; }
      else if (!on && inG) {
        inG = false;
        if (y - s0 > 12) cells.push([s0, y]);
      }
    }
    if (inG && y1 - s0 > 12) cells.push([s0, y1]);
    return cells;
  }

  // glyph 預處理（產線同款）：緊裁字形 + 縮 h48 + 白底襯線，畫布高恆 48
  function prepGlyph(pg, xa, xb, ya, yb) {
    const { g, w } = pg;
    let xl = xb, xr = xa;
    for (let y = ya; y < yb; y++)
      for (let x = xa; x < xb; x++)
        if (g[y * w + x] < pg.ink) { if (x < xl) xl = x; if (x > xr) xr = x; }
    if (xr <= xl) return null;
    const gw = xr - xl + 1, gh = yb - ya;
    if (gw < 8 || gh < 14) return null;
    // 墨密度檢查：裝飾塊（近全黑）與空白剔除
    let inkCnt = 0;
    for (let y = ya; y < yb; y++)
      for (let x = xl; x <= xr; x++) if (g[y * w + x] < pg.ink) inkCnt++;
    const density = inkCnt / (gw * gh);
    if (density > 0.62 || density < 0.05) return null;
    const rh = 48, rw = Math.max(6, Math.round(gw * rh / gh));
    const out = document.createElement("canvas");
    out.width = rw + 16; out.height = 48;
    const ox = out.getContext("2d");
    ox.fillStyle = "#ffffff"; ox.fillRect(0, 0, out.width, out.height);
    const tmp = document.createElement("canvas");
    tmp.width = gw; tmp.height = gh;
    const td = ox.createImageData(gw, gh);
    for (let y = 0; y < gh; y++)
      for (let x = 0; x < gw; x++) {
        const gv = g[(ya + y) * w + xl + x];
        const p = (y * gw + x) * 4;
        td.data[p] = td.data[p + 1] = td.data[p + 2] = gv;
        td.data[p + 3] = 255;
      }
    tmp.getContext("2d").putImageData(td, 0, 0);
    ox.drawImage(tmp, 0, 0, gw, gh, 8, 0, rw, 48);
    return out;
  }

  function recPreprocess(canvases) {
    const W = Math.max(...canvases.map(c => c.width));
    const blob = new Float32Array(canvases.length * 3 * 48 * W).fill(1);   // 白底填充
    canvases.forEach((c, k) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, 48).data;
      for (let y = 0; y < 48; y++) for (let x = 0; x < c.width; x++) {
        const p = (y * c.width + x) * 4;
        const v = (d[p] / 255 - 0.5) / 0.5;      // 灰度（紅通道）
        const base = k * 3 * 48 * W;
        blob[base + y * W + x] = v;
        blob[base + 48 * W + y * W + x] = v;
        blob[base + 2 * 48 * W + y * W + x] = v;
      }
    });
    return { blob, W, n: canvases.length };
  }

  // rec 輸出 [B, L, C]：時間步 argmax + CTC 折疊
  function ctcDecode(arr, L, C) {
    let out = "", last = -1, conf = 0, n = 0;
    for (let t = 0; t < L; t++) {
      let mi = 0, mv = -1e9;
      const base = t * C;
      for (let c = 1; c < C; c++)
        if (arr[base + c] > mv) { mv = arr[base + c]; mi = c; }
      if (mi !== last && mi > 0 && mi < chars.length) out += chars[mi];
      if (mi > 0) { conf += mv; n++; }
      last = mi;
    }
    return { text: out.trim(), conf: n ? conf / n : 0 };
  }

  async function run(file) {
    await ensure();
    status("檢測中…"); prog(0.15);
    const { cv, natW, natH } = await fileToCanvas(file, 1600);
    const pre = detPreprocess(cv);
    const t0 = performance.now();
    const detOut = await detSess.run({ [detSess.inputNames[0]]:
      new ort.Tensor("float32", pre.blob, [1, 3, pre.h, pre.w]) });
    const prob = detOut[detSess.outputNames[0]].data;
    status("解析文本框…"); prog(0.4);
    const inv = 1 / pre.scale;
    // 中性膨胀（r=6：恰好桥接字符间距、不桥接行/列间距）出框，
    // 再按框长宽比判页面向：横排=宽行条，竖排=高列条
    const neutral = dbBoxes(prob, pre.w, pre.h, 0.3, 6, 6);
    const toNat = bl => bl.map(b => ({
      x0: b.x0 * inv, y0: b.y0 * inv, x1: b.x1 * inv, y1: b.y1 * inv }));
    // 丟棄巨大框（版框環/整頁塊：面積 > 25% 頁面）
    const pageArea = cv.width * cv.height;
    const natAll = toNat(neutral).filter(b =>
      (b.x1 - b.x0) * (b.y1 - b.y0) < pageArea * 0.25);
    const tall = natAll.filter(b => (b.y1 - b.y0) > (b.x1 - b.x0) * 1.3).length;
    const verticalPage = (natAll.length && tall >= natAll.length * 0.5) ||
      cv.height / cv.width > 2.5;   // 细长图（单栏裁剪）直接走投影
    const natBoxes = natAll;
    console.log("DBG 方向:", verticalPage ? "竖排" : "横排", " 框数:", natAll.length);
    const pg = pageGray(cv);

    // 單元組裝：豎排框（h>1.5w）→ 行帶內投影取列切格；橫排框 → 整行 rec
    const jobs = [];
    const units = [];
    if (verticalPage) {
      // 豎排頁混合策略：
      // A) det 錨點 + 行帶內投影取列（玉釧緣类规整刻本，实測最通讀）
      // B) 錨點失敗（平均每框 < 6 格）→ 整頁投影切列兜底（版框重的書）
      const yTop = Math.round(cv.height * 0.06);
      const yBot = Math.round(cv.height * 0.95);
      let aJobs = 0, aUnits = 0;
      for (const b of natBoxes) {
        const bw = b.x1 - b.x0, bh = b.y1 - b.y0;
        if (bh <= bw * 1.3) continue;
        const ya0 = Math.max(0, Math.round(b.y0));
        const yb0 = Math.min(cv.height, Math.round(b.y1));
        const cx = Math.round((b.x0 + b.x1) / 2);
        const cr = colRange(pg, ya0, yb0, cx);
        if (!cr) continue;
        const u = { box: { x0: cr[0], y0: ya0, x1: cr[1], y1: yb0 },
                    vertical: true, chunkIdxs: [] };
        const cells = rowCells(pg, cr[0], cr[1], ya0, yb0);
        const tiles = [];
        for (const [ya, yb] of cells) {
          const t = prepGlyph(pg, cr[0], cr[1], ya, yb);
          if (t) tiles.push(t);
        }
        if (!tiles.length) continue;
        aUnits++;
        for (let i = 0; i < tiles.length; i += 5) {
          const grp = tiles.slice(i, i + 5);
          const Wc = grp.reduce((a, t) => a + t.width, 0);
          const line = document.createElement("canvas");
          line.width = Wc; line.height = 48;
          const lx = line.getContext("2d");
          lx.fillStyle = "#ffffff"; lx.fillRect(0, 0, Wc, 48);
          let xx = 0;
          for (const t of grp) { lx.drawImage(t, xx, 0); xx += t.width; }
          jobs.push({ img: line });
          u.chunkIdxs.push(jobs.length - 1);
        }
        units.push(u);
      }
      aJobs = jobs.length;
      const avg = aUnits ? jobs.length / aUnits : 0;
      if (aUnits < 3 || avg < 2) {   // 每框平均不足 2 块拼行 = 切格失败
        // 兜底 B：整頁投影切列
        jobs.length = 0; units.length = 0;
        const cols = pageColumns(pg, yTop, yBot);
        console.log("DBGV 錨點不足（框", aUnits, "均", avg.toFixed(1), "）→ 投影列", cols.length);
        for (const [xa, xb] of cols) {
          const u = { box: { x0: xa, y0: yTop, x1: xb, y1: yBot },
                      vertical: true, chunkIdxs: [] };
          const cells = rowCells(pg, xa, xb, yTop, yBot);
          const tiles = [];
          for (const [ya, yb] of cells) {
            const t = prepGlyph(pg, xa, xb, ya, yb);
            if (t) tiles.push(t);
          }
          for (let i = 0; i < tiles.length; i += 5) {
            const grp = tiles.slice(i, i + 5);
            const Wc = grp.reduce((a, t) => a + t.width, 0);
            const line = document.createElement("canvas");
            line.width = Wc; line.height = 48;
            const lx = line.getContext("2d");
            lx.fillStyle = "#ffffff"; lx.fillRect(0, 0, Wc, 48);
            let xx = 0;
            for (const t of grp) { lx.drawImage(t, xx, 0); xx += t.width; }
            jobs.push({ img: line });
            u.chunkIdxs.push(jobs.length - 1);
          }
          units.push(u);
        }
      } else {
        console.log("DBGV 錨點路徑：框", aUnits, "均", avg.toFixed(1), "格");
      }
    } else for (const b of natBoxes) {
      const bw = b.x1 - b.x0, bh = b.y1 - b.y0;
      {
        const bw2 = Math.round(bw), bh2 = Math.round(bh);
        const rw = Math.max(8, Math.min(320, Math.round(48 * bw2 / bh2)));
        const c2 = document.createElement("canvas");
        c2.width = rw + 16; c2.height = 48;
        const c2x = c2.getContext("2d");
        c2x.fillStyle = "#ffffff"; c2x.fillRect(0, 0, c2.width, c2.height);
        c2x.drawImage(cv, b.x0, b.y0, bw2, bh2, 8, 0, rw, 48);
        jobs.push({ img: c2 });
        units.push({ box: b, vertical: false, jobIdx: jobs.length - 1 });
      }
    }

    // 批量識別
    const B = 8;
    let done = 0;
    for (let i = 0; i < jobs.length; i += B) {
      const sel = jobs.slice(i, i + B);
      const { blob, W, n } = recPreprocess(sel.map(j => j.img));
      const out = await recSess.run({ [recSess.inputNames[0]]:
        new ort.Tensor("float32", blob, [n, 3, 48, W]) });
      const raw = out[recSess.outputNames[0]].data;
      const dims = out[recSess.outputNames[0]].dims;
      const L = dims[1], C = dims[2];
      for (let k = 0; k < n; k++)
        sel[k].res = ctcDecode(raw.subarray(k * L * C, (k + 1) * L * C), L, C);
      done += n;
      status(`識別中… ${done} / ${jobs.length} 單元`);
      prog(0.4 + 0.55 * done / Math.max(1, jobs.length));
      await new Promise(r => setTimeout(r, 0));
    }

    // 匯出
    const texts = units.map(u => {
      if (!u.vertical) {
        const j = jobs[u.jobIdx];
        return { box: u.box, text: j && j.res ? j.res.text : "",
                 conf: j && j.res ? j.res.conf : 0 };
      }
      const t = (u.chunkIdxs || []).map(k => (jobs[k].res && jobs[k].res.text) || "").join("");
      return { box: u.box, text: t, conf: 0.8, vertical: true };
    }).filter(t => t.text);

    prog(1);
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    status(`完成：${natBoxes.length} 個文本框 / ${jobs.length} 個識別單元，耗時 ${dt}s（全本機推理）`);
    setTimeout(() => prog(-1), 800);
    return { cv, natW, natH, boxes: natBoxes, texts };
  }

  return { run };
})();

/* ── 現場辨識 UI ── */
(function () {
  const $ = s => document.querySelector(s);
  const dz = $("#dropzone"), fin = $("#file-in");
  dz.addEventListener("click", () => fin.click());
  ["dragover", "dragenter"].forEach(e =>
    dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(e =>
    dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", ev => handle(ev.dataTransfer.files[0]));
  fin.addEventListener("change", () => handle(fin.files[0]));

  async function handle(file) {
    if (!file || !file.type.startsWith("image")) return;
    $("#ocr-result").style.display = "block";
    try {
      const r = await LiveOCR.run(file);
      const img = $("#ocr-img");
      img.src = URL.createObjectURL(file);
      const svg = $("#ocr-overlay");
      img.onload = () => {
        svg.setAttribute("viewBox", `0 0 ${r.natW} ${r.natH}`);
        svg.style.height = img.clientHeight + "px";
        svg.innerHTML = r.boxes.map(b =>
          `<rect x="${b.x0}" y="${b.y0}" width="${b.x1 - b.x0}" height="${b.y1 - b.y0}"
           fill="rgba(168,52,31,.05)" stroke="rgba(168,52,31,.7)" stroke-width="2"/>`).join("");
      };
      $("#ocr-lines").innerHTML = r.texts
        .map(t => `<div class="ln">${escT(t.text)}${t.conf && !t.vertical ? `<span class="conf">${Math.round(t.conf * 100)}%</span>` : ""}</div>`)
        .join("") || "<div class='ln'>未識別出文本</div>";
    } catch (err) {
      document.getElementById("ocr-status").textContent = "出錯：" + err.message;
    }
  }
  function escT(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
})();
