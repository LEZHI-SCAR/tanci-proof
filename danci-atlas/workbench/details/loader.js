/**
 * D-⑬：明細分片按需加載器
 *
 * items.js 原本把 22,012 條的詳情（ctx_k/ctx_z/argmax/…）一次性塞進 8.87MB，
 * 導致 DOMContentLoaded 1,328 ms。
 *
 * 做法：詳情按 id 區間切成 16 片（details/dNN.js，每片 ~317KB），
 *       只有打開某條時才加載它所在的那一片（瀏覽器會緩存）。
 *
 * 註：file:// 下 fetch 受限 ⇒ 用動態 <script> 注入（window.DETAILS_NN 數組）。
 */
(function () {
  const N = 16;
  const loaded = {};
  const pending = {};

  function scriptFor(i) {
    return "details/d" + String(i).padStart(2, "0") + ".js";
  }

  function inject(i) {
    return new Promise(function (resolve) {
      if (loaded[i]) { resolve(window["DETAILS_" + String(i).padStart(2, "0")]); return; }
      if (pending[i]) { pending[i].push(resolve); return; }
      pending[i] = [resolve];
      const s = document.createElement("script");
      s.src = scriptFor(i);
      s.onload = function () {
        loaded[i] = true;
        const arr = window["DETAILS_" + String(i).padStart(2, "0")] || [];
        const byId = {};
        for (let k = 0; k < arr.length; k++) byId[arr[k].id] = arr[k];
        pending[i].forEach(function (r) { r(byId); });
        delete pending[i];
      };
      s.onerror = function () {
        pending[i].forEach(function (r) { r(null); });
        delete pending[i];
      };
      document.head.appendChild(s);
    });
  }

  // id → 該條所在分片（與 build_light_data.py 的分片規則一致）
  function shardOf(id, maxid) {
    const size = Math.ceil(maxid / N);
    return Math.floor(id / size);
  }

  window.DETAILS_LOADER = function (id) {
    const maxid = (window.ITEMS_LIGHT && window.ITEMS_LIGHT.length)
      ? Math.max.apply(null, window.ITEMS_LIGHT.map(function (x) { return x.id; })) + 1
      : 22012;
    const i = shardOf(id, maxid);
    return inject(i).then(function (byId) {
      return byId ? (byId[id] || null) : null;
    });
  };
})();
