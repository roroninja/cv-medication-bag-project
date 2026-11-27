// 拍照引導前端：每 ~350ms 把縮小的預覽畫面送到筆電分析，依結果用語音與框線提示，
// 條件全部符合 1 秒後自動連拍 3 張（提示長輩稍微轉動手機，讓反光位置改變）。
const $ = (id) => document.getElementById(id);
const FRAME_MS = 350, HOLD_MS = 1000, BURST = 3, BURST_GAP = 450;
let stream = null, running = false, okSince = 0, lastSpoken = { text: "", at: 0 }, scanId = null, meds = [];

function show(id) {
  for (const s of document.querySelectorAll("section")) s.hidden = s.id !== id;
  window.scrollTo(0, 0);
}
function speak(text, force) {
  if (!("speechSynthesis" in window) || !text) return;
  const now = Date.now();
  if (!force && text === lastSpoken.text && now - lastSpoken.at < 6000) return;
  if (!force && now - lastSpoken.at < 2500) return;
  lastSpoken = { text, at: now };
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "zh-TW"; u.rate = 0.9;
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// ---------------- 相機 ----------------
async function startCamera() {
  speak(" ", true); // iOS 需要使用者點擊後才允許發聲
  show("s-live");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1440 } },
    });
  } catch (e) {
    alert("無法開啟相機（需要 https 網址並允許相機權限）。請改用「用手機相機拍」。");
    show("s-start");
    return;
  }
  const v = $("video");
  v.srcObject = stream;
  await v.play();
  running = true;
  speak("請把整個藥袋放進畫面裡", true);
  loop();
}
function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
}

function grab(width) {
  const v = $("video");
  const w = width || v.videoWidth, h = Math.round(v.videoHeight * w / v.videoWidth);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").drawImage(v, 0, 0, w, h);
  return new Promise(r => c.toBlob(r, "image/jpeg", width ? 0.6 : 0.92));
}

async function loop() {
  if (!running) return;
  const t0 = Date.now();
  try {
    const fd = new FormData();
    fd.append("frame", await grab(640), "f.jpg");
    const r = await (await fetch("/api/frame", { method: "POST", body: fd })).json();
    if (!running) return;
    drawOverlay(r);
    const hint = $("hint");
    hint.firstChild.textContent = r.hint;
    hint.classList.toggle("good", r.ok);
    $("checks").textContent = r.checks.document_found
      ? `亮度 ${r.checks.brightness.toFixed(0)}｜清晰度 ${(r.checks.blur || 0).toFixed(0)}｜佔畫面 ${(100 * (r.checks.area_ratio || 0)).toFixed(0)}%｜反光 ${(100 * (r.checks.glare_ratio || 0)).toFixed(1)}%`
      : `亮度 ${r.checks.brightness.toFixed(0)}｜尚未找到藥袋`;
    if (r.ok) {
      okSince = okSince || Date.now();
      const p = Math.min(1, (Date.now() - okSince) / HOLD_MS);
      $("prog").style.width = (p * 100) + "%";
      speak(r.hint);
      if (p >= 1) return burst();
    } else {
      okSince = 0;
      $("prog").style.width = "0";
      speak(r.hint);
    }
  } catch (e) { /* 網路抖動就略過這一張 */ }
  setTimeout(loop, Math.max(0, FRAME_MS - (Date.now() - t0)));
}

function drawOverlay(r) {
  const cv = $("overlay"), box = $("cam"), v = $("video");
  const dpr = window.devicePixelRatio || 1;
  cv.width = box.clientWidth * dpr; cv.height = box.clientHeight * dpr;
  const g = cv.getContext("2d");
  g.clearRect(0, 0, cv.width, cv.height);
  if (!r.corners) return;
  // video 用 object-fit: cover 顯示，要換算座標
  const s = Math.max(cv.width / v.videoWidth, cv.height / v.videoHeight);
  const ox = (cv.width - v.videoWidth * s) / 2, oy = (cv.height - v.videoHeight * s) / 2;
  g.lineWidth = 6 * dpr;
  g.strokeStyle = r.ok ? "#3BD47F" : "#FF5A36";
  g.beginPath();
  r.corners.forEach(([x, y], i) => {
    const px = ox + x * v.videoWidth * s, py = oy + y * v.videoHeight * s;
    i ? g.lineTo(px, py) : g.moveTo(px, py);
  });
  g.closePath(); g.stroke();
}

async function burst() {
  running = false;
  speak("很好，拍照中，請把手機慢慢轉一點點", true);
  const blobs = [];
  for (let i = 0; i < BURST; i++) {
    const f = $("flash"); f.style.opacity = 0.7; setTimeout(() => f.style.opacity = 0, 120);
    blobs.push(await grab());
    await new Promise(r => setTimeout(r, BURST_GAP));
  }
  stopCamera();
  upload(blobs);
}

// ---------------- 上傳辨識 ----------------
async function upload(blobs) {
  show("s-busy");
  speak("拍好了，正在辨識，請稍等", true);
  const fd = new FormData();
  blobs.forEach((b, i) => fd.append("images", b, `img${i}.jpg`));
  try {
    const r = await fetch(`/api/process?t=${encodeURIComponent(T)}`, { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.status);
    renderResult(d);
  } catch (e) {
    alert("辨識失敗：" + e.message + "\n請再拍一次。");
    show("s-start");
  }
}

// ---------------- 確認卡片 ----------------
const MEAL_OPTS = [["after", "飯後"], ["before", "飯前"], ["with", "隨餐"], ["bedtime", "睡前"], ["none", "不限"]];
const TPD_OPTS = [["1", "一天 1 次"], ["2", "一天 2 次"], ["3", "一天 3 次"], ["4", "一天 4 次"], ["prn", "需要時才吃"]];
const UNIT_OPTS = ["顆", "包", "片", "毫升", "匙"];

function renderResult(d) {
  scanId = d.id;
  meds = d.medications.map(m => ({ ...m }));
  $("masked").src = d.masked_image || "";
  $("retake").innerHTML = d.retake && d.retake.length
    ? `<div class="card notice"><b>照片可能不夠清楚：</b>${d.retake.map(esc).join("、")}。<br>請特別檢查下面的內容，或按「重拍」。</div>` : "";
  $("tech").textContent =
    `OCR 引擎：${d.ocr_engine}　解析：${d.parse_source}\n` +
    `藥袋偵測：${(d.detect || []).map(x => x.method).join(", ")}\n` +
    `反光比例：${(100 * d.glare.glare_before).toFixed(2)}% → ${(100 * d.glare.glare_after).toFixed(2)}%（${d.glare.n_images} 張）\n` +
    `遮蔽個資：${d.pii_masked} 處（${(d.pii_types || []).join(", ")}）\n` +
    `處理時間：${JSON.stringify(d.timing)}\n\n辨識文字（已遮蔽）：\n${(d.rows || []).join("\n")}`;
  drawMeds();
  show("s-result");
  speak(spoken(), true);
}

function spoken() {
  return meds.map(m => m.summary.replace(/：/, "，") + "。提醒時間：" +
    ((m.reminders || []).map(r => r.time.replace(":", "點") + "分").join("、") || "需要時再吃")).join("。") +
    "。如果正確，請按確認。";
}

function sel(opts, val, field, i) {
  return `<select onchange="edit(${i},'${field}',this.value)">` +
    opts.map(([v, t]) => `<option value="${v}" ${String(val) === v ? "selected" : ""}>${t}</option>`).join("") + "</select>";
}

function drawMeds() {
  $("medlist").innerHTML = meds.map((m, i) => {
    const tpd = m.prn ? "prn" : (m.times_per_day || "");
    const miss = (m.missing || []).length ? `<p class="muted" style="color:var(--orange)">⚠️ 有欄位沒認出來，請補上</p>` : "";
    return `<div class="card medcard">
      <label>藥名</label><input value="${esc(m.name)}" onchange="edit(${i},'name',this.value)">
      ${m.db_match ? `<p class="muted">已比對健保藥品清單：${esc(m.db_match.en)}（相似度 ${(m.db_match.score * 100).toFixed(0)}%）</p>` : ""}
      ${miss}
      <div class="grid2">
        <div><label>每次</label><div class="row">
          <input type="number" min="0.5" step="0.5" value="${m.dose_amount ?? ""}" onchange="edit(${i},'dose_amount',this.value)">
          ${sel(UNIT_OPTS.map(u => [u, u]), m.dose_unit || "顆", "dose_unit", i)}</div></div>
        <div><label>次數</label>${sel(TPD_OPTS, tpd, "times_per_day", i)}</div>
        <div><label>飯前／飯後</label>${sel(MEAL_OPTS, m.meal_relation || "after", "meal_relation", i)}</div>
        <div><label>共幾天</label><input type="number" min="1" value="${m.days ?? ""}" onchange="edit(${i},'days',this.value)"></div>
      </div>
      <label>提醒時間</label>
      <div class="times">${(m.reminders || []).map(r => `<span title="${esc(r.label)}">${r.time}</span>`).join("") || "<span>需要時才吃</span>"}</div>
      <p class="muted">${esc((m.reminders || []).map(r => r.label).join("、"))}</p>
      ${meds.length > 1 ? `<button class="btn small secondary" onclick="removeMed(${i})">這不是藥，移除</button>` : ""}
    </div>`;
  }).join("");
}

async function edit(i, field, value) {
  const m = meds[i];
  if (field === "times_per_day") {
    m.prn = value === "prn";
    m.times_per_day = m.prn ? null : value;
    m.slots = null; m.interval_hours = null;   // 使用者改了次數，就照預設時段重排
  } else if (field === "meal_relation") {
    m.meal_relation = value; m.slots = null; m.interval_hours = null;
  } else {
    m[field] = value;
  }
  const r = await (await fetch("/api/preview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ t: T, medications: meds })
  })).json();
  meds = r.medications;
  drawMeds();
}
function removeMed(i) { meds.splice(i, 1); drawMeds(); }

async function confirmAll() {
  if (meds.some(m => !m.name)) { alert("請先填上藥名"); return; }
  const r = await (await fetch("/api/confirm", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ t: T, scan_id: scanId, medications: meds })
  })).json();
  $("done-msg").textContent = r.message;
  show("s-done");
  speak("已經幫您設定好提醒，時間到了會通知您", true);
}

// ---------------- 綁定按鈕 ----------------
$("btn-start").onclick = startCamera;
$("btn-cancel").onclick = () => { stopCamera(); show("s-start"); };
$("btn-manual").onclick = () => { okSince = 0; burst(); };
$("btn-read").onclick = () => speak(spoken(), true);
$("btn-confirm").onclick = confirmAll;
$("btn-again").onclick = () => location.href = `/camera?t=${encodeURIComponent(T)}`;
$("file-in").onchange = (e) => { const fs = [...e.target.files]; if (fs.length) upload(fs); };
if (PRELOADED) renderResult(PRELOADED);
