/* ═══ 說書朗讀：Web Speech 分句抑揚頓挫 + WebAudio 配樂 ducking ═══ */
window.Narrator = (function () {
  const bg = new Audio("assets/audio/bg_loop.wav");
  bg.loop = true;
  bg.volume = 0.45;
  const song = new Audio("assets/audio/chang_pilot.wav");
  song.loop = false;
  song.volume = 1.0;

  let mode = "read";                 // read | song
  let sents = [];                    // [{tokens:[...], el, startTok}]
  let onSent = null;                 // callback(sentIdx)
  let playing = false;
  let idx = 0;
  let musicOn = true;
  const MUSIC_SPEAK = 0.10, MUSIC_IDLE = 0.45;

  // ── 七言格律停顿（2/2/3）：把格律直接写进朗读文本 ──
  // Web Speech 不支持 SSML，改为在每 7 字韵句的第 2、4 字后插逗号，
  // TTS 引擎见逗号自然停顿；不足 7 字的散文串保持原标点不动。
  function addMeter(text) {
    const HAN = /[\u4e00-\u9fff]/;
    let out = "", buf = "";
    const flush = () => {
      if (!buf) return;
      const g = Math.floor(buf.length / 7);
      if (g === 0) { out += buf; buf = ""; return; }
      for (let i = 0; i < g; i++) {
        const s7 = buf.slice(i * 7, i * 7 + 7);
        out += s7.slice(0, 2) + "，" + s7.slice(2, 4) + "，" + s7.slice(4);
      }
      out += buf.slice(g * 7);
      buf = "";
    };
    for (const ch of text) {
      if (HAN.test(ch)) buf += ch;
      else { flush(); out += ch; }
    }
    flush();
    return out;
  }
  let ZH_VOICES = [];
  function refreshVoices() {
    ZH_VOICES = speechSynthesis.getVoices().filter(v => /^zh|cmn/i.test(v.lang));
  }
  refreshVoices();
  if (typeof speechSynthesis !== "undefined")
    speechSynthesis.onvoiceschanged = refreshVoices;   // 语音列表异步加载
  function pickVoice() {
    if (!ZH_VOICES.length) refreshVoices();
    // 偏好男声/叙事感：名字含 云希/云健/云杰/Yunxi/Yunjian/Kangkang/NEOME
    const pref = ZH_VOICES.find(v => /Yunjian|云健|Yunxi|云希|Kangkang|康康|Yunyang/.test(v.name));
    return pref || ZH_VOICES[0] || null;
  }
  window.__zhVoiceCount = () => { refreshVoices(); return ZH_VOICES.length; };

  function setMode(m) { mode = m; }
  function setMusic(on) {
    musicOn = on;
    if (!on) { bg.pause(); }
    else if (playing || mode === "song") { bg.play().catch(() => {}); }
  }
  function setVol(v) { bg.volume = v; }
  function duck(level) {
    bg.volume = musicOn ? level : 0;
  }

  function load(pageTokens, modernEl, cb) {
    // 分句：按 。！？； 切，标点归前句
    sents = [];
    let cur = [];
    pageTokens.forEach((tk, i) => {
      cur.push({ ...tk, el: modernEl.querySelectorAll(".tk")[i] });
      if ("。！？；".includes(tk.c) || i === pageTokens.length - 1) {
        const prev = sents.length ? sents[sents.length - 1].startTok : 0;
        sents.push({ tokens: cur, startTok: prev, text: cur.map(t => t.c).join("") });
        cur = [];
      }
    });
    onSent = cb;
    return sents.length;
  }

  function highlight(si) {
    if (onSent) onSent(si);
  }

  function speakSentence(si) {
    return new Promise(resolve => {
      const s = sents[si];
      if (!s) return resolve();
      const u = new SpeechSynthesisUtterance(addMeter(s.text));
      const v = pickVoice();
      if (v) u.voice = v;
      u.lang = v ? v.lang : "zh-CN";
      u.rate = 0.92 + 0.05 * (si % 2);
      u.volume = 1;
      u.pitch = 0.98 + 0.07 * (si % 3) - (/[。！？]/.test(s.text.slice(-1)) ? 0.04 : 0);
      duck(MUSIC_SPEAK);
      let done = false, started = false;
      const finish = () => {
        if (!done) { done = true; clearTimeout(wd1); clearTimeout(wd2);
                     duck(MUSIC_IDLE); resolve(); }
      };
      // 看门狗1：1.5s 未开始（ utterance 被静默丢弃）→ 跳过此句继续
      const wd1 = setTimeout(() => { if (!started) finish(); }, 1500);
      // 看门狗2：按字数估算的上限，防 onend 永不触发卡死整条链
      const wd2 = setTimeout(finish, 1500 + s.text.length * 220 + 2000);
      u.onstart = () => { started = true; playing = true; highlight(si); };
      u.onend = finish;
      u.onerror = finish;
      speechSynthesis.speak(u);
    });
  }

  async function play() {
    if (mode === "song") {
      playing = true;
      bg.play().catch(() => {});
      song.currentTime = 0;
      song.play();
      song.onended = () => { playing = false; bg.volume = musicOn ? MUSIC_IDLE : 0; };
      return;
    }
    playing = true;
    if (musicOn) bg.play().catch(() => {});
    duck(MUSIC_IDLE);
    speechSynthesis.cancel();
    await new Promise(r => setTimeout(r, 180));   // cancel→speak 竞态规避
    for (idx = 0; idx < sents.length && playing; idx++) {
      await speakSentence(idx);
      // 句间停顿：句号长、逗号短
      const tail = sents[idx].text.slice(-1);
      const pause = "。！？".includes(tail) ? 420 : 180;
      await new Promise(r => setTimeout(r, pause));
    }
    playing = false;
    duck(MUSIC_IDLE);
  }

  function stop() {
    playing = false;
    speechSynthesis.cancel();
    song.pause();
    duck(MUSIC_IDLE);
  }

  function progress() {
    return mode === "song"
      ? (song.duration ? song.currentTime / song.duration : 0)
      : (sents.length ? idx / sents.length : 0);
  }
  function totalSec() {
    return mode === "song" ? (song.duration || 0) : estimateSec();
  }
  function curSec() {
    if (mode === "song") return song.currentTime || 0;
    // 朗读：估算 = 已读句数 × 平均时长
    let acc = 0;
    for (let i = 0; i < Math.min(idx, sents.length); i++)
      acc += estSent(sents[i]);
    return acc;
  }
  function estSent(s) { return Math.max(1.2, s.text.length * 0.22); }
  function estimateSec() {
    return sents.reduce((a, s) => a + estSent(s), 0);
  }

  return { load, play, stop, setMode, setMusic, setVol, progress,
           totalSec, curSec, bg, song, sents,
           get playing() { return playing; } };
})();
