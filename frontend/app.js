// FareCheck Web Console — Zero-dependency ES module client.
// Uses DOM textContent/createElement exclusively to avoid XSS from API/CSV strings.

const state = {
  apiKey: sessionStorage.getItem("farecheck_api_key") || "",
  bulkPreview: [],
  bulkReportUrl: null,
  bulkFilename: "audited_receipts.csv",
  priorityReportUrl: null,
  priorityFilename: "priority_queue.csv",
  modelInfoLoaded: false,
};

const PRESETS = {
  midtown: {
    pickup: "2019-04-03T12:00:00",
    dropoff: "2019-04-03T12:18:00",
    distance: 3.0,
    passengers: 1,
    tolls: 0,
    pickup_borough: "Manhattan",
    dropoff_borough: "Manhattan",
  },
  jfk: {
    pickup: "2019-03-18T09:15:00",
    dropoff: "2019-03-18T09:52:30",
    distance: 11.4,
    passengers: 1,
    tolls: 5.76,
    pickup_borough: "Queens",
    dropoff_borough: "Manhattan",
  },
  overnight: {
    pickup: "2019-03-31T23:50:00",
    dropoff: "2019-04-01T00:10:00",
    distance: 4.2,
    passengers: 2,
    tolls: 0,
    pickup_borough: "Manhattan",
    dropoff_borough: "Brooklyn",
  },
};

const STATUS_META = {
  Normal: { badge: "badge-normal", bar: "bar-fill-normal" },
  Review: { badge: "badge-review", bar: "bar-fill-review" },
  "High priority": { badge: "badge-high", bar: "bar-fill-high" },
  "Check data": { badge: "badge-info", bar: "bar-fill-info" },
  "Outside range": { badge: "badge-neutral", bar: "bar-fill-neutral" },
};

// ---------- Helpers ----------

const $ = (id) => document.getElementById(id);

function fmtUsd(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const num = Number(value);
  const sign = num < 0 ? "-" : "";
  return `${sign}$${Math.abs(num).toFixed(2)}`;
}

function fmtSignedUsd(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const num = Number(value);
  const sign = num > 0 ? "+" : num < 0 ? "-" : "";
  return `${sign}$${Math.abs(num).toFixed(2)}`;
}

function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m ${rem}s`;
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function toApiTimestamp(localInputValue) {
  if (!localInputValue) return "";
  const cleaned = localInputValue.replace("T", " ").trim();
  // Ensure HH:MM:SS format even if browser omits seconds when :00
  return /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/.test(cleaned) ? `${cleaned}:00` : cleaned;
}

function makeBadge(label) {
  const span = document.createElement("span");
  const meta = STATUS_META[label] || { badge: "badge-neutral" };
  span.className = `badge ${meta.badge}`;
  span.textContent = label || "—";
  return span;
}

function showError(title, message) {
  $("global-alert-title").textContent = title;
  $("global-alert-message").textContent = message;
  $("global-alert").hidden = false;
  $("global-alert").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function hideError() {
  $("global-alert").hidden = true;
}

function apiHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.apiKey) headers["X-API-Key"] = state.apiKey;
  return headers;
}

function extractApiError(body, status) {
  if (body && body.error) {
    const base = body.error.message || `Request failed (${status})`;
    if (body.error.details && Array.isArray(body.error.details.errors)) {
      const list = body.error.details.errors
        .map((e) => `${e.field}: ${e.message}`)
        .join("\n");
      return list ? `${base}\n${list}` : base;
    }
    return base;
  }
  return `Request failed with HTTP ${status}`;
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: apiHeaders(options.headers || {}),
  });
  let body = null;
  const ct = response.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    body = await response.json();
  }
  if (!response.ok) {
    throw new Error(extractApiError(body, response.status));
  }
  return body;
}

async function downloadReport(url, filename) {
  try {
    const resp = await fetch(url, { headers: apiHeaders() });
    if (!resp.ok) {
      throw new Error(`Could not download report (HTTP ${resp.status}).`);
    }
    const blob = await resp.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(objUrl);
  } catch (err) {
    showError("Download failed", err.message);
  }
}

function setBusy(button, busy, busyLabel) {
  if (!button.dataset.origLabel) button.dataset.origLabel = button.textContent;
  button.disabled = busy;
  button.textContent = busy ? busyLabel : button.dataset.origLabel;
}

// ---------- Theme ----------

function initTheme() {
  const saved = localStorage.getItem("farecheck_theme");
  if (saved === "light" || saved === "dark") {
    document.documentElement.setAttribute("data-theme", saved);
  }
  $("theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const isDark = current ? current === "dark" : prefersDark;
    const next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("farecheck_theme", next);
  });
}

// ---------- Tabs (keyboard accessible) ----------

function activateTab(tabName) {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  tabs.forEach((tab) => {
    const selected = tab.dataset.tab === tabName;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  panels.forEach((panel) => {
    panel.hidden = panel.id !== `panel-${tabName}`;
  });
  hideError();
  if (tabName === "model" && !state.modelInfoLoaded) {
    loadModelInfo();
  }
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight") {
        event.preventDefault();
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        activateTab(next.dataset.tab);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        activateTab(prev.dataset.tab);
      }
    });
  });
}

// ---------- API Key Dialog ----------

function initApiKeyDialog() {
  const dialog = $("api-key-dialog");
  $("api-key-btn").addEventListener("click", () => {
    $("api-key-input").value = state.apiKey;
    dialog.showModal();
  });
  $("api-key-close").addEventListener("click", () => dialog.close());
  $("api-key-clear").addEventListener("click", () => {
    state.apiKey = "";
    sessionStorage.removeItem("farecheck_api_key");
    $("api-key-input").value = "";
    dialog.close();
  });
  $("api-key-form").addEventListener("submit", () => {
    const val = $("api-key-input").value.trim();
    state.apiKey = val;
    if (val) sessionStorage.setItem("farecheck_api_key", val);
    else sessionStorage.removeItem("farecheck_api_key");
  });
}

// ---------- Health Poll ----------

async function checkHealth() {
  const pill = $("health-pill");
  const text = $("health-text");
  try {
    const resp = await fetch("/health");
    const data = await resp.json();
    pill.classList.remove("is-healthy", "is-degraded", "is-unhealthy");
    if (data.status === "healthy") {
      pill.classList.add("is-healthy");
      text.textContent = "API Healthy • Audit Ready";
    } else if (data.status === "degraded") {
      pill.classList.add("is-degraded");
      text.textContent = "Predict Ready • Audit Missing";
    } else {
      pill.classList.add("is-unhealthy");
      text.textContent = "Model Unavailable";
    }
    const reasons = [
      data.model?.reason ? `Model: ${data.model.reason}` : "Model: loaded",
      data.audit_engine?.reason ? `Audit: ${data.audit_engine.reason}` : "Audit: loaded",
    ];
    pill.title = reasons.join("\n");
  } catch {
    pill.classList.remove("is-healthy", "is-degraded");
    pill.classList.add("is-unhealthy");
    text.textContent = "API Offline";
  }
}

// ---------- Predict ----------

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  $("p-pickup").value = p.pickup;
  $("p-dropoff").value = p.dropoff;
  $("p-distance").value = p.distance;
  $("p-passengers").value = p.passengers;
  $("p-tolls").value = p.tolls;
  $("p-pickup-borough").value = p.pickup_borough;
  $("p-dropoff-borough").value = p.dropoff_borough;
}

function initPredict() {
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  $("send-to-audit-btn").addEventListener("click", () => {
    $("a-pickup").value = $("p-pickup").value;
    $("a-dropoff").value = $("p-dropoff").value;
    $("a-distance").value = $("p-distance").value;
    $("a-passengers").value = $("p-passengers").value;
    $("a-tolls").value = $("p-tolls").value;
    $("a-pickup-borough").value = $("p-pickup-borough").value;
    $("a-dropoff-borough").value = $("p-dropoff-borough").value;
    activateTab("audit");
  });

  $("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const btn = $("predict-submit");
    setBusy(btn, true, "Predicting…");

    const payload = {
      pickup: toApiTimestamp($("p-pickup").value),
      dropoff: toApiTimestamp($("p-dropoff").value),
      distance: Number($("p-distance").value),
      passengers: Number($("p-passengers").value),
      tolls: Number($("p-tolls").value),
      pickup_borough: $("p-pickup-borough").value,
      dropoff_borough: $("p-dropoff-borough").value,
    };

    try {
      const res = await apiFetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = res.data;
      $("pred-fare-value").textContent = fmtUsd(d.predicted_fare);
      $("pred-duration").textContent = fmtDuration(d.duration_seconds);
      $("pred-duration-sec").textContent = `${Math.round(d.duration_seconds)} sec`;
      $("pred-distance").textContent = `${d.distance_miles.toFixed(2)} mi`;
      const mph = d.duration_seconds > 0 ? d.distance_miles / (d.duration_seconds / 3600) : 0;
      $("pred-speed").textContent = `${mph.toFixed(1)} mph avg`;
      $("predict-empty").hidden = true;
      $("predict-result").hidden = false;
    } catch (err) {
      showError("Prediction failed", err.message);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ---------- Single Audit ----------

function initSingleAudit() {
  document.querySelectorAll("[data-audit-fare]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("a-fare").value = btn.dataset.auditFare;
    });
  });

  $("audit-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const btn = $("audit-submit");
    setBusy(btn, true, "Auditing…");

    const payload = {
      receipt_id: $("a-receipt-id").value.trim() || null,
      fare: Number($("a-fare").value),
      pickup: toApiTimestamp($("a-pickup").value),
      dropoff: toApiTimestamp($("a-dropoff").value),
      distance: Number($("a-distance").value),
      passengers: Number($("a-passengers").value),
      tolls: Number($("a-tolls").value),
      pickup_borough: $("a-pickup-borough").value,
      dropoff_borough: $("a-dropoff-borough").value,
    };

    try {
      const res = await apiFetch("/api/v1/audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = res.data;
      const badge = $("audit-status-badge");
      const meta = STATUS_META[d.status] || { badge: "badge-neutral" };
      badge.className = `badge ${meta.badge}`;
      badge.textContent = d.status;
      badge.hidden = false;

      $("audit-excess").textContent = fmtSignedUsd(d.excess_amount);
      $("audit-explanation").textContent = d.explanation;
      $("audit-actual").textContent = fmtUsd(d.actual_fare);
      $("audit-predicted").textContent = fmtUsd(d.predicted_fare);
      $("audit-deviation").textContent =
        d.percentage_deviation !== null ? `${d.percentage_deviation.toFixed(1)}%` : "—";
      $("audit-band").textContent = d.distance_band || "—";
      $("audit-thresh-review").textContent = fmtUsd(d.thresholds?.review_above_usd);
      $("audit-thresh-high").textContent = fmtUsd(d.thresholds?.high_above_usd);

      // Update visual gauge relative to expected fare
      const hasGauge =
        d.predicted_fare !== null &&
        d.thresholds?.review_above_usd !== null &&
        d.thresholds?.high_above_usd !== null;
      $("audit-gauge").hidden = !hasGauge;
      if (hasGauge) {
        const exp = d.predicted_fare;
        const rev = exp + d.thresholds.review_above_usd;
        const high = exp + d.thresholds.high_above_usd;
        const minV = exp - Math.max(2, d.thresholds.high_above_usd * 0.75);
        const maxV = Math.max(high + Math.max(2, d.thresholds.high_above_usd * 1.25), d.actual_fare + 0.5);
        const span = Math.max(0.01, maxV - minV);
        const pct = (v) => `${Math.max(0, Math.min(100, ((v - minV) / span) * 100)).toFixed(2)}%`;

        $("gauge-expected").textContent = fmtUsd(exp);
        $("gauge-review").textContent = fmtUsd(rev);
        $("gauge-high").textContent = fmtUsd(high);
        $("gauge-band-review").style.left = pct(rev);
        $("gauge-band-review").style.width = `${Math.max(0, ((high - rev) / span) * 100).toFixed(2)}%`;
        $("gauge-band-high").style.left = pct(high);
        $("gauge-band-high").style.right = "0";
        $("gauge-marker").style.left = pct(d.actual_fare);
      }

      $("audit-empty").hidden = true;
      $("audit-result").hidden = false;
    } catch (err) {
      showError("Audit failed", err.message);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ---------- Dropzones ----------

function initDropzones() {
  document.querySelectorAll(".dropzone").forEach((zone) => {
    const input = zone.querySelector('input[type="file"]');
    const label = $(`${input.id}-name`);

    const updateLabel = () => {
      if (input.files && input.files.length > 0) {
        const f = input.files[0];
        const kb = (f.size / 1024).toFixed(1);
        label.textContent = `Selected: ${f.name} (${kb} KB)`;
        label.hidden = false;
      } else {
        label.hidden = true;
      }
    };

    input.addEventListener("change", updateLabel);
    ["dragenter", "dragover"].forEach((evt) => {
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.remove("is-dragover");
      });
    });
    zone.addEventListener("drop", (e) => {
      if (e.dataTransfer?.files?.length) {
        input.files = e.dataTransfer.files;
        updateLabel();
      }
    });
  });
}

// ---------- Sample CSV generator ----------

function downloadSampleReceiptsCsv() {
  const rows = [
    ["receipt_id", "pickup", "dropoff", "passengers", "distance", "tolls", "pickup_borough", "dropoff_borough", "fare"],
    ["REC-0001", "2019-03-15 08:10:00", "2019-03-15 08:28:00", "1", "3.00", "0", "Manhattan", "Manhattan", "14.00"],
    ["REC-0002", "2019-03-15 09:05:00", "2019-03-15 09:23:00", "1", "3.00", "0", "Manhattan", "Manhattan", "15.50"],
    ["REC-0003", "2019-03-15 10:15:00", "2019-03-15 10:33:00", "1", "3.00", "0", "Manhattan", "Manhattan", "22.00"],
    ["REC-0004", "2019-03-15 12:00:00", "2019-03-15 12:08:00", "2", "1.40", "0", "Manhattan", "Manhattan", "7.50"],
    ["REC-0005", "2019-03-15 14:20:00", "2019-03-15 14:55:00", "1", "10.50", "5.76", "Queens", "Manhattan", "39.00"],
    ["REC-0006", "2019-03-15 16:00:00", "2019-03-15 16:12:00", "1", "2.10", "0", "Brooklyn", "Brooklyn", "11.00"],
    ["REC-0007", "2019-03-31 23:50:00", "2019-04-01 00:10:00", "2", "4.20", "0", "Manhattan", "Brooklyn", "16.00"],
    ["REC-0008", "2019-03-15 18:10:00", "2019-03-15 18:45:00", "1", "7.50", "0", "Manhattan", "Bronx", "36.50"],
    ["REC-0009", "2019-03-15 19:00:00", "2019-03-15 19:10:00", "1", "1.80", "0", "Staten Island", "Manhattan", "9.00"],
    ["REC-0010", "2019-03-15 20:00:00", "2019-03-15 20:15:00", "1", "-2.00", "0", "Manhattan", "Manhattan", "8.00"],
    ["REC-0011", "2019-03-15 21:00:00", "2019-03-15 21:40:00", "1", "65.00", "0", "Manhattan", "Queens", "140.00"],
    ["REC-0012", "2019-03-15 22:00:00", "2019-03-15 22:14:00", "1", "2.40", "0", "Manhattan", "Manhattan", "11.50"],
  ];
  const csv = rows.map((r) => r.join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "farecheck_sample_receipts.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ---------- Bulk Audit ----------

function renderBulkTable() {
  const filter = $("bulk-status-filter").value;
  const query = $("bulk-search").value.trim().toLowerCase();
  const tbody = $("bulk-tbody");
  tbody.replaceChildren();

  const rows = state.bulkPreview.filter((r) => {
    if (filter !== "ALL" && r.status !== filter) return false;
    if (query && !String(r.receipt_id ?? "").toLowerCase().includes(query)) return false;
    return true;
  });

  if (rows.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.className = "muted";
    td.textContent = "No preview rows match the current filter.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const r of rows) {
    const tr = document.createElement("tr");
    const add = (text, cls = "") => {
      const td = document.createElement("td");
      if (cls) td.className = cls;
      td.textContent = text;
      tr.appendChild(td);
    };
    add(String(r.row_id ?? "—"), "num");
    add(String(r.receipt_id ?? "—"));
    const statusTd = document.createElement("td");
    statusTd.appendChild(makeBadge(r.status));
    tr.appendChild(statusTd);
    add(fmtUsd(r.fare), "num");
    add(fmtUsd(r.expected_fare), "num");
    add(fmtSignedUsd(r.gap_usd), "num");
    add(r.deviation_pct !== null && r.deviation_pct !== undefined ? `${Number(r.deviation_pct).toFixed(1)}%` : "—", "num");
    add(r.distance_band ?? "—");
    add(r.reason ?? "—");
    tbody.appendChild(tr);
  }
}

function renderStatusBars(counts, total) {
  const wrap = $("bulk-bars");
  wrap.replaceChildren();
  const order = ["Normal", "Review", "High priority", "Check data", "Outside range"];
  for (const status of order) {
    const count = Number(counts[status] || 0);
    const pct = total > 0 ? (count / total) * 100 : 0;
    const row = document.createElement("div");
    row.className = "bar-row";

    const label = document.createElement("span");
    label.textContent = status;

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    const meta = STATUS_META[status] || { bar: "bar-fill-neutral" };
    fill.className = `bar-fill ${meta.bar}`;
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    const num = document.createElement("span");
    num.className = "bar-count tabular";
    num.textContent = `${count} (${pct.toFixed(0)}%)`;

    row.append(label, track, num);
    wrap.appendChild(row);
  }
}

function initBulkAudit() {
  $("download-sample-csv").addEventListener("click", downloadSampleReceiptsCsv);
  $("bulk-status-filter").addEventListener("change", renderBulkTable);
  $("bulk-search").addEventListener("input", renderBulkTable);
  $("bulk-download-btn").addEventListener("click", () => {
    if (state.bulkReportUrl) downloadReport(state.bulkReportUrl, state.bulkFilename);
  });

  $("bulk-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const input = $("bulk-file");
    if (!input.files || input.files.length === 0) {
      showError("No file selected", "Choose or drop a UTF-8 CSV file before running a bulk audit.");
      return;
    }
    const file = input.files[0];
    const btn = $("bulk-submit");
    setBusy(btn, true, "Auditing CSV…");

    const fd = new FormData();
    fd.append("file", file);

    try {
      const res = await apiFetch("/api/v1/audit/bulk", { method: "POST", body: fd });
      const d = res.data;
      $("b-total").textContent = d.total_rows.toLocaleString();
      $("b-coverage").textContent = `${d.model_coverage_pct.toFixed(1)}%`;
      $("b-scored").textContent = d.scored_rows.toLocaleString();
      $("b-unscored").textContent = `${d.invalid_rows} / ${d.outside_range_rows}`;
      $("b-excess").textContent = fmtUsd(d.total_excess_usd_flagged);

      state.bulkPreview = d.preview || [];
      state.bulkReportUrl = d.download_url;
      state.bulkFilename = `audited_${file.name}`;
      $("bulk-download-btn").disabled = !state.bulkReportUrl;

      renderStatusBars(d.status_counts || {}, d.total_rows);
      renderBulkTable();
      $("bulk-results").hidden = false;
    } catch (err) {
      showError("Bulk audit failed", err.message);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ---------- Priority Queue ----------

function initPriorityQueue() {
  const mode = $("pq-mode");
  const valWrap = $("pq-value-wrap");
  const valLabel = $("pq-value-label");
  const valInput = $("pq-value");

  mode.addEventListener("change", () => {
    if (mode.value === "default") {
      valWrap.hidden = true;
    } else if (mode.value === "pct") {
      valWrap.hidden = false;
      valLabel.textContent = "Percentage of receipts (e.g. 5 for 5%)";
      valInput.value = "5";
      valInput.min = "0.1";
      valInput.max = "100";
      valInput.step = "0.1";
    } else {
      valWrap.hidden = false;
      valLabel.textContent = "Max receipts to review";
      valInput.value = "10";
      valInput.min = "0";
      valInput.max = "50000";
      valInput.step = "1";
    }
  });

  $("priority-download-btn").addEventListener("click", () => {
    if (state.priorityReportUrl) downloadReport(state.priorityReportUrl, state.priorityFilename);
  });

  $("priority-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const input = $("priority-file");
    if (!input.files || input.files.length === 0) {
      showError("No file selected", "Choose or drop a UTF-8 CSV file to generate a priority queue.");
      return;
    }
    const file = input.files[0];
    const params = new URLSearchParams();
    if (mode.value === "pct") {
      const pct = Number(valInput.value) / 100;
      if (!(pct > 0 && pct <= 1)) {
        showError("Invalid budget", "Enter a percentage greater than 0 and up to 100.");
        return;
      }
      params.set("budget_pct", String(pct));
    } else if (mode.value === "count") {
      params.set("budget", String(Math.max(0, Math.floor(Number(valInput.value)))));
    }

    const btn = $("priority-submit");
    setBusy(btn, true, "Ranking…");
    const fd = new FormData();
    fd.append("file", file);

    try {
      const query = params.toString() ? `?${params.toString()}` : "";
      const res = await apiFetch(`/api/v1/audit/priority${query}`, { method: "POST", body: fd });
      const d = res.data;

      $("pq-total").textContent = d.total_rows.toLocaleString();
      $("pq-flagged").textContent = d.flagged_rows_total.toLocaleString();
      $("pq-budget").textContent = `${d.budget_requested} (${d.budget_pct_effective}%)`;
      $("pq-returned").textContent = d.returned_rows.toLocaleString();
      $("pq-coverage").textContent = `${d.model_coverage_pct.toFixed(1)}%`;

      state.priorityReportUrl = d.download_url;
      state.priorityFilename = `priority_queue_${file.name}`;
      $("priority-download-btn").disabled = !state.priorityReportUrl;

      const tbody = $("priority-tbody");
      tbody.replaceChildren();
      if (!d.queue || d.queue.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 8;
        td.className = "muted";
        td.textContent = "No flagged receipts within the selected budget.";
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        for (const r of d.queue) {
          const tr = document.createElement("tr");
          const add = (text, cls = "") => {
            const td = document.createElement("td");
            if (cls) td.className = cls;
            td.textContent = text;
            tr.appendChild(td);
          };
          add(String(r.rank ?? "—"), "num");
          add(String(r.receipt_id ?? "—"));
          const st = document.createElement("td");
          st.appendChild(makeBadge(r.status));
          tr.appendChild(st);
          add(fmtUsd(r.fare), "num");
          add(fmtUsd(r.expected_fare), "num");
          add(fmtSignedUsd(r.gap_usd), "num");
          add(r.deviation_pct !== null && r.deviation_pct !== undefined ? `${Number(r.deviation_pct).toFixed(1)}%` : "—", "num");
          add(r.distance_band ?? "—");
          tbody.appendChild(tr);
        }
      }
      $("priority-results").hidden = false;
    } catch (err) {
      showError("Priority queue failed", err.message);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ---------- Model Info & Evaluation ----------

async function loadModelInfo() {
  const container = $("model-info-body");
  container.replaceChildren();
  const loading = document.createElement("p");
  loading.className = "muted";
  loading.textContent = "Loading model metadata…";
  container.appendChild(loading);

  try {
    const res = await apiFetch("/api/v1/model/info");
    const d = res.data;
    state.modelInfoLoaded = true;
    container.replaceChildren();

    const grid = document.createElement("div");
    grid.className = "meta-list";
    const items = [
      ["Estimator", d.estimator_class],
      ["Polynomial Degree", String(d.polynomial_degree)],
      ["Ridge Alpha", String(d.ridge_alpha)],
      ["Features (In → Out)", `${d.input_feature_count} → ${d.transformed_feature_count}`],
      ["Runtime sklearn", d.runtime_sklearn_version],
      ["Version Match", d.sklearn_version_compatible ? "Compatible" : "Mismatch Warning"],
      ["Billing Leakage", d.has_billing_leakage ? "Detected" : "None"],
      ["Uses Tolls", d.uses_tolls ? "Yes" : "No"],
    ];
    for (const [k, v] of items) {
      const box = document.createElement("div");
      box.className = "stat-box";
      const lbl = document.createElement("span");
      lbl.className = "stat-label";
      lbl.textContent = k;
      const val = document.createElement("span");
      val.className = "stat-value";
      val.textContent = v;
      box.append(lbl, val);
      grid.appendChild(box);
    }
    container.appendChild(grid);

    const addBoroughSection = (title, list) => {
      const wrap = document.createElement("div");
      const lbl = document.createElement("span");
      lbl.className = "stat-label";
      lbl.textContent = title;
      const pills = document.createElement("div");
      pills.className = "pill-list";
      for (const b of list || []) {
        const pill = document.createElement("span");
        pill.className = "badge badge-neutral";
        pill.textContent = b;
        pills.appendChild(pill);
      }
      wrap.append(lbl, pills);
      container.appendChild(wrap);
    };
    addBoroughSection("Supported pickup boroughs", d.supported_pickup_boroughs);
    addBoroughSection("Supported dropoff boroughs", d.supported_dropoff_boroughs);

    const details = document.createElement("details");
    details.className = "feature-details";
    const summary = document.createElement("summary");
    summary.textContent = `Expected features (${d.expected_features.length})`;
    const ol = document.createElement("ol");
    ol.className = "feature-ol";
    for (const feat of d.expected_features) {
      const li = document.createElement("li");
      li.textContent = feat;
      ol.appendChild(li);
    }
    details.append(summary, ol);
    container.appendChild(details);
  } catch (err) {
    container.replaceChildren();
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = err.message;
    container.appendChild(p);
  }
}

function initEvaluation() {
  $("refresh-model-info").addEventListener("click", loadModelInfo);
  $("eval-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const input = $("eval-file");
    if (!input.files || input.files.length === 0) {
      showError("No file selected", "Choose or drop a labeled CSV file to evaluate the pipeline.");
      return;
    }
    const btn = $("eval-submit");
    setBusy(btn, true, "Evaluating…");
    const fd = new FormData();
    fd.append("file", input.files[0]);

    try {
      const res = await apiFetch("/api/v1/evaluate", { method: "POST", body: fd });
      const d = res.data;
      $("ev-r2").textContent = d.r2_score !== null ? d.r2_score.toFixed(4) : "—";
      $("ev-mae").textContent = fmtUsd(d.mae_usd);
      $("ev-rmse").textContent = fmtUsd(d.rmse_usd);
      $("ev-mse").textContent = d.mse_usd !== null ? d.mse_usd.toFixed(4) : "—";
      $("ev-within2").textContent = d.pct_within_2_usd !== null ? `${d.pct_within_2_usd.toFixed(1)}%` : "—";
      $("ev-coverage").textContent = `${d.prediction_coverage_pct.toFixed(1)}%`;
      $("ev-meta").textContent =
        `Detected format: ${d.format_detected} • Total: ${d.total_records.toLocaleString()} • ` +
        `Valid: ${d.valid_records.toLocaleString()} • Invalid: ${d.invalid_records.toLocaleString()} • ` +
        `Scored: ${d.scored_records.toLocaleString()}`;
      $("eval-results").hidden = false;
    } catch (err) {
      showError("Evaluation failed", err.message);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ---------- Boot ----------

$("global-alert-close").addEventListener("click", hideError);
initTheme();
initTabs();
initApiKeyDialog();
initDropzones();
initPredict();
initSingleAudit();
initBulkAudit();
initPriorityQueue();
initEvaluation();
checkHealth();
setInterval(checkHealth, 30000);
