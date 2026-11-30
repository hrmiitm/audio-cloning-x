"use strict";
const $ = (s) => document.querySelector(s);
const ICON = {
  play: '<svg viewBox="0 0 24 24"><path d="M7 5v14l12-7z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 24 24"><path d="M8 5v14M16 5v14" stroke-width="3"/></svg>',
  down: '<svg viewBox="0 0 24 24"><path d="M12 4v12M7 11l5 5 5-5M5 20h14"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  film: '<svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/></svg>',
};
const S = { state: null, voice: localStorage.getItem("voice"), source: null, mode: "auto", sigs: {} };
const preview = new Audio();

const fmtDur = (s) => { s = Math.round(s || 0); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), err ? 6000 : 3000);
}
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
async function upload(kind, blob, name) {
  const r = await fetch(`/api/upload?kind=${kind}&name=${encodeURIComponent(name)}`, { method: "POST", body: blob });
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
// re-render a list only when its content changed, so playing audio isn't interrupted
function changed(key, data) { const sig = JSON.stringify(data); if (S.sigs[key] === sig) return false; S.sigs[key] = sig; return true; }

/* ---------- state ---------- */
async function refresh() {
  try { S.state = await api("/api/state"); } catch { return; }
  const st = S.state;
  const dot = $("#sys .dot");
  dot.className = "dot" + (st.model === "loading" ? " loading" : st.model === "error" ? " error" : "");
  $("#sysText").textContent = st.model === "loading" ? "Loading model…" : st.model === "error" ? `Model error: ${st.error}`
    : `Ready${st.gpu ? ` · GPU ${st.gpu.used_gb}/${st.gpu.total_gb} GB` : ""}${st.ram_gb ? ` · RAM ${st.ram_gb} GB` : ""}`;
  if (!st.voices.some((v) => v.id === S.voice)) S.voice = (st.voices.find((v) => /carl/i.test(v.name)) || st.voices[0] || {}).id;
  renderVoices(); renderSources(); renderFiles("#results", st.results, "results", "No results yet. Convert something above.");
  renderFiles("#recordings", st.recordings, "recordings", "Turn the live mic on and press Record to save a session.");
  renderInputs(); renderLive(st.live); renderConvertTo();
}

function renderVoices() {
  const list = S.state.voices;
  if (!changed("voices", [list.map((v) => v.id), S.voice])) return;
  $("#voiceList").innerHTML = list.map((v) => `
    <li class="voice${v.id === S.voice ? " sel" : ""}" data-id="${esc(v.id)}">
      <button class="play" data-url="${esc(v.url)}" title="Preview">${ICON.play}</button>
      <div class="meta"><div class="name">${esc(v.name)}</div>
        <div class="sub">${fmtDur(v.duration)}${v.kind === "uploaded" ? " · uploaded" : ""}${v.note ? ` · ${esc(v.note)}` : ""}</div></div>
      ${v.kind === "uploaded" ? `<button class="icon-btn danger" data-del="${esc(v.id)}" title="Delete">${ICON.trash}</button>` : ""}
    </li>`).join("") || '<li class="hint">No voices yet. Upload or record one.</li>';
}
$("#voiceList").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del]"), play = e.target.closest(".play"), li = e.target.closest(".voice");
  if (del) { e.stopPropagation(); if (confirmDel()) await removeFile(del.dataset.del); return; }
  if (play) { e.stopPropagation(); togglePreview(play); return; }
  if (li) { S.voice = li.dataset.id; localStorage.setItem("voice", S.voice); S.sigs.voices = null; renderVoices(); renderConvertTo(); renderLive(S.state.live, true); }
});
function togglePreview(btn) {
  const on = btn.classList.contains("on");
  document.querySelectorAll(".play.on").forEach((b) => { b.classList.remove("on"); b.innerHTML = ICON.play; });
  if (on) { preview.pause(); return; }
  preview.src = btn.dataset.url; preview.play(); btn.classList.add("on"); btn.innerHTML = ICON.pause;
  preview.onended = () => { btn.classList.remove("on"); btn.innerHTML = ICON.play; };
}
const confirmDel = () => true;  // no blocking dialogs; deletions are of generated/uploaded files only
async function removeFile(id) {
  try { await api("/api/delete", { id }); toast("Deleted"); } catch (e) { toast(e.message, true); }
  refresh();
}

function renderSources() {
  const list = [...S.state.sources, ...S.state.recordings.filter((r) => r.id.endsWith("_in.wav"))];
  if (!list.some((s) => s.id === S.source)) S.source = list[0]?.id || null;
  if (!changed("sources", [list.map((s) => s.id), S.source])) return;
  $("#sourceSel").innerHTML = list.map((s) => `<option value="${esc(s.id)}"${s.id === S.source ? " selected" : ""}>${esc(s.name)} · ${fmtDur(s.duration)}${s.video ? " · video" : ""}</option>`).join("")
    || "<option value=''>Upload or record audio first</option>";
  setSourcePlayer();
}
function setSourcePlayer() {
  const all = [...S.state.sources, ...S.state.recordings];
  const s = all.find((x) => x.id === S.source);
  const p = $("#sourcePlayer");
  if (s) { if (!p.src.endsWith(s.url)) p.src = s.url; p.hidden = false; } else { p.removeAttribute("src"); p.hidden = true; }
  $("#delSource").disabled = !s || !S.state.sources.some((x) => x.id === S.source);
}
$("#sourceSel").addEventListener("change", (e) => { S.source = e.target.value; S.sigs.sources = null; renderSources(); renderConvertTo(); });
$("#delSource").addEventListener("click", () => S.source && removeFile(S.source));

function renderConvertTo() {
  const v = S.state.voices.find((x) => x.id === S.voice);
  const all = [...S.state.sources, ...S.state.recordings];
  const s = all.find((x) => x.id === S.source);
  $("#convertTo").innerHTML = s && v ? `<b>${esc(s.name)}</b> → <b>${esc(v.name)}</b>` : v ? `Add your audio to convert into <b>${esc(v.name)}</b>` : "Pick a target voice";
  $("#convertBtn").disabled = !(s && v) || S.state.model !== "ready" || S.converting;
}

function renderFiles(sel, list, key, empty) {
  if (!changed(key, list.map((f) => f.id))) return;
  $(sel).innerHTML = list.map((f) => `
    <li class="file">
      <div class="file-head">
        <div class="meta"><div class="name">${esc(f.name)}</div>
          <div class="sub">${fmtDur(f.duration)}${f.mode ? ` · ${f.mode}` : ""}${f.seconds ? ` · done in ${f.seconds}s` : ""} · ${new Date(f.mtime * 1000).toLocaleString()}</div></div>
        <div class="file-actions">
          <a class="icon-btn" href="${esc(f.url)}?download" title="Download wav">${ICON.down}</a>
          ${f.video_url ? `<a class="icon-btn" href="${esc(f.video_url)}?download" title="Download video">${ICON.film}</a>` : ""}
          <button class="icon-btn danger" data-del="${esc(f.id)}" title="Delete">${ICON.trash}</button>
        </div>
      </div>
      ${f.video_url ? `<video controls preload="metadata" src="${esc(f.video_url)}"></video>` : `<audio controls preload="none" src="${esc(f.url)}"></audio>`}
    </li>`).join("") || `<li class="empty">${empty}</li>`;
}
for (const sel of ["#results", "#recordings"]) $(sel).addEventListener("click", (e) => { const d = e.target.closest("[data-del]"); if (d) removeFile(d.dataset.del); });

/* ---------- uploads & recording ---------- */
async function handleFile(kind, file) {
  if (!file) return;
  toast(`Uploading ${file.name}…`);
  try {
    const entry = await upload(kind, file, file.name);
    if (kind === "voice") { S.voice = entry.id; localStorage.setItem("voice", S.voice); } else S.source = entry.id;
    toast(`Added ${entry.name} (${fmtDur(entry.duration)})${entry.note ? " · " + entry.note : ""}`);
    refresh();
  } catch (e) { toast(e.message, true); }
}
$("#voiceFile").addEventListener("change", (e) => { handleFile("voice", e.target.files[0]); e.target.value = ""; });
$("#sourceFile").addEventListener("change", (e) => { handleFile("source", e.target.files[0]); e.target.value = ""; });
$("#browse").addEventListener("click", () => $("#sourceFile").click());
const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile("source", e.dataTransfer.files[0]));

let rec = null;
document.querySelectorAll("[data-record]").forEach((btn) => btn.addEventListener("click", async () => {
  if (rec) { rec.stop(); return; }
  const kind = btn.dataset.record, label = btn.querySelector("span"), orig = label.textContent;
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: false } }); }
  catch (e) { toast("Microphone permission denied", true); return; }
  const chunks = [], mr = new MediaRecorder(stream);
  const t0 = Date.now(), tick = setInterval(() => (label.textContent = `Stop · ${fmtDur((Date.now() - t0) / 1000)}`), 250);
  mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  mr.onstop = async () => {
    clearInterval(tick); stream.getTracks().forEach((t) => t.stop()); rec = null;
    btn.classList.remove("recording"); label.textContent = orig;
    const blob = new Blob(chunks, { type: mr.mimeType });
    const name = `${kind === "voice" ? "voice" : "my-recording"}-${new Date().toTimeString().slice(0, 8).replace(/:/g, "")}.webm`;
    await handleFile(kind, new File([blob], name));
  };
  rec = mr; mr.start(250); btn.classList.add("recording"); label.textContent = "Stop · 0:00";
}));

/* ---------- convert ---------- */
$("#mode").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  S.mode = b.dataset.v; document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("on", x === b));
});
$("#convertBtn").addEventListener("click", async () => {
  const msg = $("#convertMsg"), bar = $("#progress");
  msg.className = "msg"; msg.textContent = "Converting…"; S.converting = true; renderConvertTo();
  bar.hidden = false; bar.classList.add("indet"); bar.firstElementChild.style.width = "";
  try {
    const { job } = await api("/api/convert", { source: S.source, voice: S.voice, mode: S.mode });
    for (;;) {
      await new Promise((r) => setTimeout(r, 400));
      const j = await api(`/api/job?id=${job}`);
      if (j.state === "running" && j.progress > 0) { bar.classList.remove("indet"); bar.firstElementChild.style.width = `${j.progress * 100}%`; }
      if (j.state === "done") { msg.textContent = `Done in ${j.result.seconds}s (${j.result.mode}).`; break; }
      if (j.state !== "running") throw new Error(j.error || "conversion failed");
    }
  } catch (e) { msg.className = "msg err"; msg.textContent = e.message; }
  S.converting = false; bar.hidden = true; refresh();
});

/* ---------- live ---------- */
function renderInputs() {
  const list = S.state.inputs;
  if (!changed("inputs", list)) return;
  const keep = $("#inputSel").value || S.state.default_input;
  $("#inputSel").innerHTML = list.map((d) => `<option value="${esc(d.name)}"${d.name === keep ? " selected" : ""}>${esc(d.label)}</option>`).join("")
    || "<option value=''>No microphone found</option>";
}
function renderLive(l, force = false) {
  if (!l) return;
  const on = !!l.on, card = $("#liveCard");
  card.classList.toggle("on", on); $("#liveBadge").hidden = !on;
  $("#liveState").textContent = on ? (l.recording ? "On · recording" : "On") : l.error ? "Stopped" : "Off";
  $("#liveBtn").textContent = on ? "Turn off" : "Turn on";
  $("#liveBtn").disabled = S.state?.model !== "ready";
  $("#inputSel").disabled = $("#presetSel").disabled = on;
  $("#monitorChk").disabled = !on; $("#monitorChk").checked = !!l.monitor;
  const recBtn = $("#liveRec"); recBtn.disabled = !on; recBtn.classList.toggle("recording", !!l.recording);
  recBtn.querySelector("span").textContent = l.recording ? `Stop · ${fmtDur(Date.now() / 1000 - l.rec_started)}` : "Record";
  const v = S.state?.voices.find((x) => x.id === (on ? l.voice : S.voice));
  $("#liveVoice").textContent = v ? v.name : "—";
  if (on) { $("#presetSel").value = l.preset; $("#liveSub").innerHTML = `Using <b>XVC_Virtual_Mic</b> · delay about ${(l.latency_ms / 1000).toFixed(1)} s`; }
  else $("#liveSub").innerHTML = l.error ? `<span class="warn">${esc(l.error)}</span>` : l.cli_running
    ? 'The command-line virtual mic is running. Stop it with <code>scripts/virtual_mic.sh stop</code> to use it here.'
    : "Speak into your mic and every app that uses <b>XVC_Virtual_Mic</b> hears the converted voice.";
  const lvl = (d) => `${Math.max(0, Math.min(100, ((d ?? -120) + 60) / 60 * 100))}%`;
  $("#mIn").style.width = on ? lvl(l.in_db) : "0"; $("#mOut").style.width = on ? lvl(l.out_db) : "0";
  $("#liveStats").innerHTML = on ? `Compute ${Math.round(l.avg_ms)} ms per ${l.budget_ms} ms step${l.backlog_ms > 200 ? ` · <span class="warn">behind ${l.backlog_ms} ms</span>` : ""}${l.skips ? ` · <span class="warn">${l.skips} skips</span>` : ""}` : "";
}
$("#liveBtn").addEventListener("click", async () => {
  const btn = $("#liveBtn"); btn.disabled = true;
  try {
    if (S.state.live.on) {
      const { saved } = await api("/api/live/stop", {});
      toast(saved.length ? "Live mic off · recording saved" : "Live mic off");
    } else {
      btn.textContent = "Starting…";
      await api("/api/live/start", { voice: S.voice, input: $("#inputSel").value, preset: $("#presetSel").value });
      toast("Live mic on · choose XVC_Virtual_Mic in your call app");
    }
  } catch (e) { toast(e.message, true); }
  btn.disabled = false; refresh();
});
$("#monitorChk").addEventListener("change", async (e) => {
  try { await api("/api/live/monitor", { on: e.target.checked }); } catch (err) { toast(err.message, true); e.target.checked = false; }
});
$("#liveRec").addEventListener("click", async () => {
  try {
    const { saved } = await api("/api/live/record", { on: !S.state.live.recording });
    if (saved.length) toast("Saved input and converted output under Live recordings");
  } catch (e) { toast(e.message, true); }
  refresh();
});

/* ---------- tabs & polling ---------- */
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  for (const id of ["convert", "live"]) $(`#tab-${id}`).hidden = id !== t.dataset.tab;
  localStorage.setItem("tab", t.dataset.tab);
}));
const savedTab = location.hash.slice(1) || localStorage.getItem("tab"); if (savedTab) document.querySelector(`.tab[data-tab="${savedTab}"]`)?.click();

async function pollLive() {
  if (S.state?.live?.on) {
    try { const l = await api("/api/live/status"); S.state.live = l; renderLive(l); } catch {}
  }
  setTimeout(pollLive, 500);
}
async function loop() { await refresh(); setTimeout(loop, S.state?.model === "loading" ? 1000 : 3000); }
loop(); pollLive();
