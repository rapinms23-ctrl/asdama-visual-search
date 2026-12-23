const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let selectedFile = null;
let allSamples = [];
let sampleFilter = "all";
let catalogLoaded = false;

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function setLoading(isLoading) {
  $("#result-loading").classList.toggle("hidden", !isLoading);
  if (isLoading) {
    $("#result-empty").classList.add("hidden");
    $("#result-content").classList.add("hidden");
  }
}

function statusLabel(status) {
  if (status === "found") return "Товар найден";
  if (status === "ambiguous") return "Точный товар не определён";
  return "Товар не найден в тестовой базе";
}

function formatEncScores(enc) {
  if (!enc) return "";
  return Object.entries(enc)
    .map(([k, v]) => `${k}: ${Number(v).toFixed(3)}`)
    .join(" · ");
}

function showToast(text) {
  let el = $("#paste-toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "paste-toast";
    el.className = "paste-toast";
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 1800);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    const old = btn.textContent;
    btn.textContent = "Скопировано!";
    setTimeout(() => { btn.textContent = old; }, 1400);
  } catch {
    showToast(`Артикул: ${text}`);
  }
}

function renderResult(data) {
  setLoading(false);
  $("#result-empty").classList.add("hidden");
  const container = $("#result-content");
  container.classList.remove("hidden");

  $("#latency-badge").textContent = `${data.elapsed_ms} мс`;
  $("#latency-badge").classList.remove("hidden");

  const status = data.status;
  const cands = data.candidates || [];
  let html = `
    <div class="status-banner ${escapeHtml(status)}">
      <div class="status-title">${escapeHtml(statusLabel(status))}</div>
      <div class="status-msg">${escapeHtml(data.message)}</div>
      ${data.reason ? `<div class="status-reason">${escapeHtml(data.reason)}</div>` : ""}
      <div class="metrics-row">
        <span class="chip">Top-1 score: ${Number(data.top_score).toFixed(3)}</span>
        <span class="chip">Отрыв (top1−top2): ${Number(data.margin).toFixed(3)}</span>
        <span class="chip">Пороги: low=${data.thresholds_used.t_low}, high=${data.thresholds_used.t_high}</span>
      </div>
    </div>
  `;

  if (status === "found" && cands.length > 0) {
    const c = cands[0];
    const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
    const imgs = c.image_urls && c.image_urls.length ? c.image_urls : [c.best_image_url];
    const cuts = c.cutout_urls && c.cutout_urls.length ? c.cutout_urls : [c.best_cutout_url || ""];
    const bestIdx = Math.max(0, imgs.indexOf(c.best_image_url));
    const hasCut = Boolean(c.best_cutout_url);

    html += `
      <div class="match-main">
        <div>
          <img id="main-match-img" src="${escapeHtml(c.best_image_url)}" data-orig="${escapeHtml(c.best_image_url)}" data-cut="${escapeHtml(c.best_cutout_url || "")}" alt="${escapeHtml(c.title)}" />
          ${
            hasCut
              ? `<div class="img-toggle-row">
                  <button type="button" class="mini-btn active" data-view-mode="orig">Оригинал WB</button>
                  <button type="button" class="mini-btn" data-view-mode="cut">Вырезка RMBG</button>
                </div>`
              : ""
          }
          ${
            imgs.length > 1
              ? `<div class="thumb-strip">
                  ${imgs
                    .map(
                      (u, i) => `
                    <button type="button" class="thumb-btn ${i === bestIdx ? "active" : ""}" data-orig="${escapeHtml(u)}" data-cut="${escapeHtml(cuts[i] || "")}">
                      <img src="${escapeHtml(u)}" alt="Ракурс ${i + 1}" />
                    </button>`
                    )
                    .join("")}
                </div>`
              : ""
          }
        </div>
        <div>
          <h3 class="match-title">${escapeHtml(c.title)}</h3>
          <dl class="kv">
            <dt>Артикул WB</dt>
            <dd><span class="article-row"><span>${escapeHtml(c.nm_id)}</span><button type="button" class="mini-btn" id="btn-copy-nm" data-nm="${escapeHtml(c.nm_id)}">Скопировать</button></span></dd>
            <dt>Бренд</dt><dd>${escapeHtml(c.brand || "—")}</dd>
            <dt>Сходство</dt>
            <dd>
              ${Number(c.score).toFixed(4)} (${escapeHtml(formatEncScores(c.encoder_scores))})
              <div class="score-bar"><div class="score-fill" style="width:${pct}%"></div></div>
            </dd>
            <dt>Ссылка</dt><dd><a href="${escapeHtml(c.url)}" target="_blank" rel="noopener">${escapeHtml(c.url)}</a></dd>
          </dl>
          <a class="wb-link" href="${escapeHtml(c.url)}" target="_blank" rel="noopener">Открыть карточку на Wildberries ↗</a>
        </div>
      </div>
    `;
  } else if (status === "ambiguous" && cands.length > 0) {
    html += `<div class="candidates-grid">`;
    cands.forEach((c, idx) => {
      const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
      html += `
        <div class="cand-card">
          <img class="cand-img" src="${escapeHtml(c.best_image_url)}" data-orig="${escapeHtml(c.best_image_url)}" data-cut="${escapeHtml(c.best_cutout_url || "")}" alt="${escapeHtml(c.title)}" />
          <div class="cand-body">
            ${
              c.best_cutout_url
                ? `<div class="img-toggle-row" style="margin-top:0;margin-bottom:4px">
                    <button type="button" class="mini-btn active" data-cand-view="orig">Оригинал</button>
                    <button type="button" class="mini-btn" data-cand-view="cut">Вырезка</button>
                  </div>`
                : ""
            }
            <div class="cand-meta">Вариант #${idx + 1} · score ${Number(c.score).toFixed(3)}</div>
            <div class="score-bar"><div class="score-fill" style="width:${pct}%"></div></div>
            <div class="cand-title">${escapeHtml(c.title)}</div>
            <div class="cand-meta">Артикул: ${escapeHtml(c.nm_id)}</div>
            <a href="${escapeHtml(c.url)}" target="_blank" rel="noopener">Открыть на WB ↗</a>
          </div>
        </div>
      `;
    });
    html += `</div>`;
  } else {
    html += `
      <div class="nearest-note">
        <strong>Совпадения выше порога отсечения не найдены.</strong><br/>
        Похоже, этой игрушки нет среди карточек в локальной тестовой базе.
        ${
          cands.length > 0
            ? `<br/>Ближайший кандидат из базы (ниже порога): <em>${escapeHtml(cands[0].title)}</em> (арт. ${escapeHtml(cands[0].nm_id)}, score=${Number(cands[0].score).toFixed(3)}).`
            : ""
        }
      </div>
    `;
  }

  const potential = data.potential_matches || [];
  if (potential.length > 0) {
    const selectedIds = new Set(cands.map((c) => c.nm_id));
    const tLow = Number(data.thresholds_used.t_low || 0);
    html += `
      <div class="potential-wrap">
        <div class="potential-head">
          <button type="button" class="btn-potential" id="btn-toggle-potential" aria-expanded="false">
            <span id="potential-btn-label">Показать потенциальные совпадения (топ-${potential.length})</span>
            <span class="chev">▾</span>
          </button>
          <div class="img-toggle-row hidden" id="potential-view-toggle" style="margin-top:0">
            <button type="button" class="mini-btn active" data-pot-view="orig">Оригинал WB</button>
            <button type="button" class="mini-btn" data-pot-view="cut">Вырезка RMBG</button>
          </div>
        </div>
        <div class="potential-list hidden" id="potential-list">
          ${potential
            .map((p, idx) => {
              const pct = Math.max(0, Math.min(100, Math.round(p.score * 100)));
              const isPrimary = status !== "not_found" && selectedIds.has(p.nm_id);
              const badge = isPrimary
                ? `<span class="pot-tag">в ответе</span>`
                : p.score < tLow
                ? `<span class="pot-tag low">ниже порога</span>`
                : "";
              return `
                <div class="pot-row">
                  <div class="pot-rank">#${idx + 1}</div>
                  <img class="pot-img" src="${escapeHtml(p.best_image_url)}" data-orig="${escapeHtml(p.best_image_url)}" data-cut="${escapeHtml(p.best_cutout_url || "")}" alt="${escapeHtml(p.title)}" loading="lazy" />
                  <div class="pot-main">
                    <div class="pot-title" title="${escapeHtml(p.title)}">${escapeHtml(p.title)}${badge}</div>
                    <div class="pot-sub">Арт. ${escapeHtml(p.nm_id)} · ${escapeHtml(formatEncScores(p.encoder_scores))}</div>
                    <div class="score-bar" style="max-width:260px"><div class="score-fill" style="width:${pct}%"></div></div>
                  </div>
                  <div class="pot-score-col">
                    <span class="pot-score-val">${Number(p.score).toFixed(4)}</span>
                    <a href="${escapeHtml(p.url)}" target="_blank" rel="noopener">Открыть WB ↗</a>
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      </div>
    `;
  }

  container.innerHTML = html;

  // Bind interactive controls for found card
  const mainImg = $("#main-match-img");
  if (mainImg) {
    let viewMode = "orig";
    const applyMainImg = () => {
      const cutUrl = mainImg.dataset.cut;
      mainImg.src = viewMode === "cut" && cutUrl ? cutUrl : mainImg.dataset.orig;
    };
    $$("[data-view-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        viewMode = btn.dataset.viewMode;
        $$("[data-view-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        applyMainImg();
      });
    });
    $$(".thumb-btn").forEach((tb) => {
      tb.addEventListener("click", () => {
        $$(".thumb-btn").forEach((x) => x.classList.toggle("active", x === tb));
        mainImg.dataset.orig = tb.dataset.orig;
        mainImg.dataset.cut = tb.dataset.cut || "";
        applyMainImg();
      });
    });
  }

  const copyBtn = $("#btn-copy-nm");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => copyText(copyBtn.dataset.nm, copyBtn));
  }

  // Bind cutout toggle on ambiguous cards
  $$(".cand-card").forEach((card) => {
    const img = card.querySelector(".cand-img");
    if (!img) return;
    card.querySelectorAll("[data-cand-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.candView;
        card.querySelectorAll("[data-cand-view]").forEach((b) => b.classList.toggle("active", b === btn));
        img.src = mode === "cut" && img.dataset.cut ? img.dataset.cut : img.dataset.orig;
      });
    });
  });

  // Bind collapsible potential matches list
  const potBtn = $("#btn-toggle-potential");
  const potList = $("#potential-list");
  const potToggle = $("#potential-view-toggle");
  const potLabel = $("#potential-btn-label");
  if (potBtn && potList) {
    const count = potList.querySelectorAll(".pot-row").length;
    potBtn.addEventListener("click", () => {
      const opening = potList.classList.contains("hidden");
      potList.classList.toggle("hidden", !opening);
      if (potToggle) potToggle.classList.toggle("hidden", !opening);
      potBtn.classList.toggle("open", opening);
      potBtn.setAttribute("aria-expanded", String(opening));
      if (potLabel) {
        potLabel.textContent = opening
          ? `Скрыть потенциальные совпадения (топ-${count})`
          : `Показать потенциальные совпадения (топ-${count})`;
      }
    });
    if (potToggle) {
      potToggle.querySelectorAll("[data-pot-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const mode = btn.dataset.potView;
          potToggle.querySelectorAll("[data-pot-view]").forEach((b) => b.classList.toggle("active", b === btn));
          potList.querySelectorAll(".pot-img").forEach((img) => {
            img.src = mode === "cut" && img.dataset.cut ? img.dataset.cut : img.dataset.orig;
          });
        });
      });
    }
  }
}

function previewFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    $("#query-preview").src = e.target.result;
    $("#query-preview").classList.remove("hidden");
    $("#drop-empty").classList.add("hidden");
    $("#btn-search").disabled = false;
    $("#btn-clear").classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

async function runUploadSearch() {
  if (!selectedFile) return;
  setLoading(true);
  const fd = new FormData();
  fd.append("file", selectedFile);
  try {
    const resp = await fetch("/api/search", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Ошибка поиска");
    renderResult(data);
  } catch (err) {
    setLoading(false);
    $("#result-content").classList.remove("hidden");
    $("#result-content").innerHTML = `<div class="status-banner not_found"><div class="status-title">Ошибка</div><div class="status-msg">${escapeHtml(err.message)}</div></div>`;
  }
}

async function runSampleSearch(sample) {
  selectedFile = null;
  $("#query-preview").src = sample.image_url;
  $("#query-preview").classList.remove("hidden");
  $("#drop-empty").classList.add("hidden");
  $("#btn-search").disabled = true;
  $("#btn-clear").classList.remove("hidden");
  setLoading(true);

  try {
    const resp = await fetch(`/api/search-sample?filename=${encodeURIComponent(sample.filename)}`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Ошибка поиска");
    renderResult(data);
  } catch (err) {
    setLoading(false);
    $("#result-content").classList.remove("hidden");
    $("#result-content").innerHTML = `<div class="status-banner not_found"><div class="status-title">Ошибка</div><div class="status-msg">${escapeHtml(err.message)}</div></div>`;
  }
}

function renderSamples() {
  const grid = $("#samples-grid");
  const list = allSamples.filter((s) => sampleFilter === "all" || s.split === sampleFilter);
  if (!list.length) {
    grid.innerHTML = `<p class="hint">Нет примеров для выбранного фильтра.</p>`;
    return;
  }
  grid.innerHTML = list
    .map(
      (s, i) => `
      <button class="sample-tile" data-idx="${i}" title="${escapeHtml(s.expected_title || s.notes || s.filename)}">
        <img src="${escapeHtml(s.image_url)}" alt="${escapeHtml(s.filename)}" loading="lazy" />
        <div class="sample-caption">
          <span class="tag ${escapeHtml(s.split)}">${s.split === "in_db" ? "в базе" : "вне базы"}</span>
          <span>${escapeHtml(s.expected_title ? s.expected_title.replace(/^ASDAMA\s*3D\s*\/\s*/i, "").slice(0, 28) : (s.notes || s.filename).slice(0, 28))}</span>
        </div>
      </button>
    `
    )
    .join("");

  $$(".sample-tile").forEach((btn) => {
    btn.addEventListener("click", () => runSampleSearch(list[Number(btn.dataset.idx)]));
  });
}

async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    const models = Object.values(h.encoders || {}).join(" + ");
    $("#meta-line").textContent = `В базе: ${h.num_products} карточек (${h.num_images} фото) · ${models} · ${h.device}`;
  } catch {
    $("#meta-line").textContent = "Не удалось получить статус сервера";
  }
}

async function loadSamples() {
  try {
    const r = await fetch("/api/samples");
    const data = await r.json();
    allSamples = data.items || [];
    if (allSamples.length > 0) {
      $("#samples-section").classList.remove("hidden");
      renderSamples();
    }
  } catch {
    // ignore
  }
}

async function loadCatalog(q = "") {
  const r = await fetch(`/api/catalog?q=${encodeURIComponent(q)}`);
  const data = await r.json();
  $("#catalog-count").textContent = `Показано карточек: ${data.total}`;
  $("#catalog-grid").innerHTML = (data.items || [])
    .map(
      (item) => `
      <div class="catalog-tile">
        <img src="${escapeHtml(item.image_url)}" alt="${escapeHtml(item.title)}" loading="lazy" />
        <div class="catalog-info">
          <strong>${escapeHtml(item.title)}</strong>
          <span class="hint">Арт. ${escapeHtml(item.nm_id)} · ${item.images_count} фото</span>
          <a href="${escapeHtml(item.url)}" target="_blank" rel="noopener">Wildberries ↗</a>
        </div>
      </div>
    `
    )
    .join("");
  catalogLoaded = true;
}

async function loadMetrics() {
  const container = $("#metrics-container");
  const r = await fetch("/api/eval-report");
  const data = await r.json();
  if (!data.available) {
    container.innerHTML = `<h2>Метрики</h2><p class="hint">Отчёт ещё не сформирован. Запустите <code>python scripts/evaluate.py --calibrate --write-config</code>.</p>`;
    return;
  }
  const s = data.summary;
  container.innerHTML = `
    <h2>Качество на реальных фото из отзывов Wildberries</h2>
    <p class="hint">Проверено запросов: ${s.total_queries} (из базы: ${s.in_db_total}, вне базы: ${s.out_db_total}). Пороги: ${escapeHtml(JSON.stringify(data.thresholds))}</p>
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-value">${(s.in_db_top1_raw_acc * 100).toFixed(1)}%</div><div class="kpi-label">Raw Top-1 recall (in_db)</div></div>
      <div class="kpi"><div class="kpi-value">${(s.in_db_top3_raw_acc * 100).toFixed(1)}%</div><div class="kpi-label">Raw Top-3 recall (in_db)</div></div>
      <div class="kpi"><div class="kpi-value">${(s.strict_acc * 100).toFixed(1)}%</div><div class="kpi-label">Строгая точность (exact + reject)</div></div>
      <div class="kpi"><div class="kpi-value">${(s.safe_or_ambiguous_rate * 100).toFixed(1)}%</div><div class="kpi-label">Верно или среди топ-3</div></div>
    </div>
    <p class="hint" style="margin-bottom:12px">
      in_db: exact=${s.in_db_exact_found}, ambiguous_hit=${s.in_db_ambiguous_with_true}, wrong=${s.in_db_wrong_found}, false_reject=${s.in_db_missed_not_found} ·
      out_of_db: correct_reject=${s.out_db_correct_not_found}, ambiguous=${s.out_db_ambiguous}, false_accept=${s.out_db_false_found}
    </p>
    <div style="overflow-x:auto">
      <table class="report-table">
        <thead>
          <tr><th>Файл</th><th>Набор</th><th>Ожидалось</th><th>Статус</th><th>Предсказано</th><th>Score</th><th>Margin</th><th>Исход</th></tr>
        </thead>
        <tbody>
          ${data.details
            .map(
              (d) => `<tr>
                <td>${escapeHtml(d.filename)}</td>
                <td>${escapeHtml(d.split)}</td>
                <td>${escapeHtml(d.expected_nm_id || "—")}</td>
                <td>${escapeHtml(d.pred_status)}</td>
                <td>${escapeHtml((d.pred_ids || []).join(", "))}</td>
                <td>${Number(d.top1_score).toFixed(3)}</td>
                <td>${Number(d.margin).toFixed(3)}</td>
                <td>${escapeHtml(d.outcome)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

// Events
$$(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    $$(".tab").forEach((t) => t.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    $(`#tab-${tab.dataset.tab}`).classList.add("active");
    if (tab.dataset.tab === "catalog" && !catalogLoaded) loadCatalog();
    if (tab.dataset.tab === "metrics") loadMetrics();
  });
});

$("#file-input").addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) previewFile(e.target.files[0]);
});

const dz = $("#drop-zone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) previewFile(e.dataTransfer.files[0]);
});

$("#btn-search").addEventListener("click", runUploadSearch);

// Ctrl+V paste image from clipboard -> instant preview & search
document.addEventListener("paste", (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  for (const item of items) {
    if (item.type && item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        // Switch to Search tab if pasting from another tab
        $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === "search"));
        $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-search"));
        previewFile(file);
        showToast("Фото вставлено из буфера — запускаю поиск...");
        runUploadSearch();
        break;
      }
    }
  }
});
$("#btn-clear").addEventListener("click", () => {
  selectedFile = null;
  $("#file-input").value = "";
  $("#query-preview").classList.add("hidden");
  $("#drop-empty").classList.remove("hidden");
  $("#btn-search").disabled = true;
  $("#btn-clear").classList.add("hidden");
  $("#latency-badge").classList.add("hidden");
  $("#result-content").classList.add("hidden");
  $("#result-empty").classList.remove("hidden");
});

$$(".pill-btn").forEach((b) => {
  b.addEventListener("click", () => {
    $$(".pill-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    sampleFilter = b.dataset.sampleFilter;
    renderSamples();
  });
});

let catalogTimer = null;
$("#catalog-search").addEventListener("input", (e) => {
  clearTimeout(catalogTimer);
  catalogTimer = setTimeout(() => loadCatalog(e.target.value), 180);
});

loadHealth();
loadSamples();
