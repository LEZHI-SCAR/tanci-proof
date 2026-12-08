/* ═══ app.js：對照閱讀主邏輯（字格聯動 / 校記 / 播放條）═══ */
(async function () {
  const $ = s => document.querySelector(s);
  const DATA = "data/yuchuanyuan/";
  let manifest = null;
  let curIdx = 0;
  let pageData = null;
  let noteTimer = null;

  // ── 視圖切換 ──
  document.querySelectorAll(".tab").forEach(t => {
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
      t.classList.add("active");
      $("#view-collate").hidden = t.dataset.view !== "collate";
      $("#view-live").hidden = t.dataset.view !== "live";
      if (t.dataset.view !== "collate") Narrator.stop();
    });
  });

  // ── 載入頁 ──
  async function loadPage(i) {
    if (!manifest || !manifest.pages.length) return;
    curIdx = (i + manifest.pages.length) % manifest.pages.length;
    const meta = manifest.pages[curIdx];
    $("#page-ind").textContent = `第 ${curIdx + 1} / ${manifest.pages.length} 頁（p${meta.page}）`;
    Narrator.stop();
    setPlay(false);
    pageData = await (await fetch(`${DATA}pages/p${String(meta.page).padStart(4, "0")}.json`)).json();
    $("#scan-img").src = DATA + meta.img;
    renderOverlay(meta);
    renderModern();
    // ★ 朗读句表加载（此前遗漏调用，导致 sents 恒为空——点播放只有音乐）
    Narrator.load(pageData.tokens, document.querySelector("#modern"),
      si => {
        document.querySelectorAll(".modern-text .tk.on").forEach(x => x.classList.remove("on"));
        const sent = Narrator.sents && Narrator.sents[si];
        if (sent) sent.tokens.forEach(t => { if (t.el) t.el.classList.add("on"); });
      });
  }

  function renderOverlay(meta) {
    const svg = $("#overlay");
    const img = $("#scan-img");
    svg.setAttribute("viewBox", `0 0 ${meta.iw} ${meta.ih}`);
    let html = "";
    pageData.chars.forEach((c, i) => {
      const cls = ["cell", c.v ? "uv" : "", c.n !== undefined ? "noteglyph" : ""]
        .filter(Boolean).join(" ");
      html += `<rect class="${cls}" data-i="${i}" x="${c.x}" y="${c.y}" width="${c.w}" height="${c.h}"/>`;
    });
    svg.innerHTML = html;
    img.onload = () => { svg.style.height = img.clientHeight + "px"; };
    if (img.complete) svg.style.height = img.clientHeight + "px";
    svg.querySelectorAll("rect").forEach(r => {
      r.addEventListener("mouseenter", () => linkHover(+r.dataset.i, true));
      r.addEventListener("mouseleave", () => linkHover(+r.dataset.i, false));
    });
  }

  function renderModern() {
    const box = $("#modern");
    const frag = [];
    let ci = 0;                       // 页内字符局部索引（流序）
    pageData.tokens.forEach((tk, i) => {
      if (tk.r < 0) {
        frag.push(`<span class="tk punct" data-t="${i}">${esc(tk.c)}</span>`);
      } else {
        const c = pageData.chars[ci++];
        const cls = ["tk", c.v ? "uv" : ""].filter(Boolean).join(" ");
        const sup = c.n !== undefined
          ? `<sup class="nt" data-n="${c.n}">${supNo(c.n)}</sup>` : "";
        frag.push(`<span class="${cls}" data-t="${i}" data-c="${ci - 1}">${esc(tk.c)}${sup}</span>`);
      }
    });
    box.innerHTML = frag.join("");
    box.querySelectorAll(".tk[data-c]").forEach(el => {
      el.addEventListener("mouseenter", () => linkHover(+el.dataset.c, true));
      el.addEventListener("mouseleave", () => linkHover(+el.dataset.c, false));
    });
    box.querySelectorAll("sup.nt").forEach(el => {
      el.addEventListener("click", e => { e.stopPropagation(); showNote(+el.dataset.n, el); });
    });
  }

  function supNo(n) { return String.fromCharCode(0x2460 + (n % 20)); }

  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // 雙向聯動：rec_pos ↔ 字格 / token
  function linkHover(ci, on) {
    const tokEl = $(`.modern-text .tk[data-c="${ci}"]`);
    if (tokEl) tokEl.classList.toggle("lit", on);
    const cell = $(`#overlay rect[data-i="${ci}"]`);
    if (cell) cell.classList.toggle("lit", on);
    if (on && tokEl) {
      const c = pageData.chars[ci];
      if (c && c.n !== undefined) showNote(c.n, tokEl, true);
    } else if (!on) {
      hideSoon();
    }
  }

  function showNote(n, anchor, autohide) {
    const pop = $("#note-pop");
    const nt = manifest.notes[n];
    if (!nt) return;
    pop.innerHTML = `<span class="tag">校記</span><br>` +
      `<span class="kb">刻本作「${esc(nt.kb)}」</span><span class="arrow">→</span>` +
      `<span class="kb">整理本作「${esc(nt.np)}」</span><br>` +
      `<span style="color:var(--ink-faint);font-size:12.5px">雙源對校：整理本（1987 排印本）用字。</span>`;
    const pane = anchor.closest(".scan-pane") || $(".modern-pane");
    const pr = anchor.getBoundingClientRect();
    const pp = pane.getBoundingClientRect();
    pop.hidden = false;
    pop.style.left = Math.min(pr.left - pp.left, pp.width - 380) + "px";
    pop.style.top = (pr.bottom - pp.top + 8) + "px";
    clearTimeout(noteTimer);
    if (autohide) noteTimer = setTimeout(hideNote, 2600);
  }
  function hideSoon() { noteTimer = setTimeout(hideNote, 900); }
  function hideNote() { $("#note-pop").hidden = true; }

  // ── 播放條 ──
  function setPlay(on) {
    $("#play").classList.toggle("playing", on);
    $("#np-state").textContent = on ? "· 朗讀中" : "· 未播放";
  }
  $("#play").addEventListener("click", () => {
    if (window.speechSynthesis &&
        !speechSynthesis.getVoices().some(v => /^zh|cmn/i.test(v.lang))) {
      $("#np-state").textContent = "· 未检测到中文语音包（建议用 Edge 浏览器）";
    }
    if (Narrator.playing) { Narrator.stop(); setPlay(false); }
    else { Narrator.play(); setPlay(true); }
  });
  $("#bg-on").addEventListener("change", e => Narrator.setMusic(e.target.checked));
  $("#bg-vol").addEventListener("input", e => Narrator.setVol(e.target.value / 100 * 0.9));
  $("#m-read").addEventListener("click", () => setMode("read"));
  $("#m-song").addEventListener("click", () => setMode("song"));
  function setMode(m) {
    Narrator.stop(); setPlay(false);
    Narrator.setMode(m);
    $("#m-read").classList.toggle("on", m === "read");
    $("#m-song").classList.toggle("on", m === "song");
    $("#np-state").textContent = m === "song" ? "· 唱段（再生緣·蔣調）" : "· 未播放";
  }
  setInterval(() => {
    if (!Narrator.playing) return;
    const t = Narrator.curSec(), d = Narrator.totalSec();
    $("#pbar-fill").style.width = (d ? t / d * 100 : 0) + "%";
    $("#ptime").textContent = `${fmt(t)} / ${fmt(d)}`;
  }, 300);
  function fmt(s) {
    s = Math.max(0, Math.round(s || 0));
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }

  $("#prev").addEventListener("click", () => loadPage(curIdx - 1));
  $("#next").addEventListener("click", () => loadPage(curIdx + 1));

  // ── 啟動 ──
  manifest = await (await fetch(DATA + "manifest.json")).json();
  loadPage(0);
})();
