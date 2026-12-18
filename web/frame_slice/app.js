// Atlas Frame slice — front-end for /frame-slice/*, a thin view over
// bench/h3_three_frame_pipeline.py. The server is the source of truth: the browser
// keeps only the project id; every screen is rebuilt from GET /frame-slice/projects/{id}.

const $ = (sel, root = document) => root.querySelector(sel);

const STEPS = [
  { n: 1, title: "Storyboard", sub: "Style + scenes" },
  { n: 2, title: "Frames", sub: "Start / middle / end" },
  { n: 3, title: "Render", sub: "Two H3 clips per scene" },
  { n: 4, title: "Assemble", sub: "Final video" },
  { n: 5, title: "Not built yet", sub: "Integration gaps" },
];
const FIELDS = [["title", "Title (review label only)", 1], ["start", "Start frame", 3], ["middle", "Middle frame", 3],
  ["end", "End frame", 3], ["motion_a", "Motion: start → middle", 2], ["motion_b", "Motion: middle → end", 2]];

const state = { frameEdits: {}, runSpent: 0, aiSpent: [], frameDrafts: {}, id: null, manifest: null, status: null, caps: null, defaults: null,
  draft: null, draftFor: null, step: 1, working: false, log: "",
  ai: { brief: "", audience: "", language: "English", visual_style: "", scenes: 5, shots_per_scene: 3, format: "narrated",
    file: null, text: "", focus: "", outline: null } };

// ------------------------------------------------------------------ helpers
// Like replaceChildren, but a panel that is not shown (null or false) leaves nothing behind;
// the native call would print the text "null".
const swap = (el, ...kids) => el.replaceChildren(...kids.flat().filter(k => k != null && k !== false));
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "disabled") el.disabled = !!v;
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function fmtErr(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map(d => d.msg ? `${(d.loc || []).join(".")}: ${d.msg}` : JSON.stringify(d)).join("\n");
  return JSON.stringify(detail);
}
class ApiError extends Error { constructor(status, detail) { super(fmtErr(detail)); this.status = status; } }

async function api(path, options = {}) {
  const res = await fetch(`/frame-slice${path}`, options);
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) throw new ApiError(res.status, data ? (data.detail ?? data) : res.statusText);
  return data;
}
const send = (method, path, body) => api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function notice(message, error = false) {
  const box = $("#notice");
  box.textContent = message;
  box.classList.toggle("error", error);
  box.classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (!error) setTimeout(() => box.classList.add("hidden"), 6000);
}
function confirmAction(message, okLabel = "Continue") {
  return new Promise(resolve => {
    const done = a => { document.removeEventListener("keydown", onKey); overlay.remove(); resolve(a); };
    const onKey = e => { if (e.key === "Escape") done(false); };
    const overlay = h("div", { class: "busy", role: "alertdialog", "aria-modal": "true" },
      h("div", { class: "busy-card" }, h("p", { style: "white-space:pre-line;color:inherit" }, message),
        h("div", { class: "actions", style: "justify-content:center;margin-top:18px" },
          h("button", { class: "button secondary", onclick: () => done(false) }, "Cancel"),
          h("button", { class: "button danger", onclick: () => done(true) }, okLabel))));
    document.addEventListener("keydown", onKey);
    document.body.append(overlay);
  });
}
async function run(title, text, fn) {
  if (state.working) return;
  state.working = true;
  renderAll();
  $("#busyTitle").textContent = title;
  $("#busyText").textContent = text || "Please keep this page open.";
  $("#busy").classList.remove("hidden");
  try { return await fn(); }
  catch (e) { notice(`${title} failed${e.status ? ` (${e.status})` : ""}:\n${e.message}`, true); }
  finally { state.working = false; $("#busy").classList.add("hidden"); await refresh(); }
}
// A file's URL carries the time it last changed (from the project status), so the browser keeps what it already has
// across reloads and fetches only the frames and clips that really changed. (A fresh ?t=Date.now() on every load
// made it download every image again.)
// Images are fetched only for the scenes you open (Load images), never all at once: a project has three full-size
// frames per scene. Kept in memory only, so a reload starts with nothing loaded.
const loadedScenes = () => state.loaded ??= new Set();
const showImages = (...ids) => ids.forEach(id => loadedScenes().add(id));
const megabytes = rels => { const b = rels.reduce((n, r) => n + (state.status?.file_bytes?.[r] || 0), 0); return b ? ` (${(b / 1048576).toFixed(1)} MB)` : ""; };
const media = rel => `/frame-slice/files/${state.id}/${rel}?v=${state.status?.mtimes?.[rel] ?? 0}`;

// Live progress while a long stage blocks the request: poll the project status
// (it is derived from the files on disk) and show done/total with a time estimate.
const fmtDur = sec => { sec = Math.round(sec); return sec >= 3600 ? `${Math.floor(sec / 3600)}h ${String(Math.floor(sec % 3600 / 60)).padStart(2, "0")}m` : `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, "0")}s`; };
// `only`: the scene ids being worked on (empty or left out: all of them), so the count is theirs, not the whole project's
async function trackProgress(kind, label, only = []) {
  const count = st => {
    const items = st.scenes.filter(sc => !only.length || only.includes(sc.id)).flatMap(sc => Object.values(sc[kind]));
    return { done: items.filter(Boolean).length, total: items.length };
  };
  const began = Date.now();
  let base = null;
  const tick = async () => {
    try {
      const { status } = await api(`/projects/${state.id}`);
      const c = count(status);
      base ??= c.done;
      const fresh = c.done - base, elapsed = (Date.now() - began) / 1000;
      const eta = fresh > 0 ? ` · about ${fmtDur(elapsed / fresh * (c.total - c.done))} left` : "";
      $("#busyText").textContent = `${c.done} of ${c.total} ${label} · elapsed ${fmtDur(elapsed)}${eta}`;
    } catch { /* keep the last text */ }
  };
  await tick();
  const timer = setInterval(tick, 5000);
  return () => clearInterval(timer);
}

async function refresh() {
  if (state.id) {
    try {
      const p = await api(`/projects/${state.id}`);
      state.manifest = p.manifest; state.status = p.status; state.caps = p.capabilities; state.videoPrompts = p.video_prompts; state.framePrompts = p.frame_prompts;
      if (state.draftFor === null) {
        state.draft = JSON.parse(JSON.stringify(p.manifest)); state.draftFor = state.id;
        restoreBrief(p.manifest);
      }
    } catch (e) { notice(e.message, true); setProject(null); return; }
  }
  renderAll();
}
// The video description and its settings are saved with a project, so opening it fills the AI panel again.
function restoreBrief(m) {
  Object.assign(state.ai, { brief: m.brief || "", audience: m.audience || "", visual_style: m.visual_style || "",
    language: m.language || "English", format: m.format || "narrated" });
}
function setProject(id) {
  state.id = id; state.manifest = state.status = null; state.log = ""; state.loaded = new Set(); state.showSheet = false;
  state.draftFor = null;                      // the draft now comes from this project
  try { id ? localStorage.setItem("atlas_frame_slice", id) : localStorage.removeItem("atlas_frame_slice"); } catch { /* blocked */ }
  if (id) refresh().then(() => go(2)); else renderAll();
}
function go(n) { state.step = n; renderAll(); }
const stepEnabled = n => n === 1 || n === 5 || !!state.id;

function stepDone(n) {
  const s = state.status;
  if (!s) return false;
  return n === 1 ? true : n === 2 ? s.frames_done === s.scenes.length
    : n === 3 ? s.clips_done === s.scenes.length : n === 4 ? s.final : false;
}

// ------------------------------------------------------------------ chrome
function renderRail() {
  $("#runPill").textContent = state.id || "No project selected";
  $("#stepNav").replaceChildren(...STEPS.map(s => h("button", {
    class: `nav-step${state.step === s.n ? " active" : ""}${stepDone(s.n) ? " done" : ""}`,
    disabled: !stepEnabled(s.n) || state.working, onclick: () => go(s.n),
  }, h("b", {}, s.n), h("span", {}, s.title, h("small", {}, s.sub)))));
  const c = state.caps || state.defaults?.capabilities;
  $("#capList").replaceChildren(...(c ? [
    ["Image API key", c.image_api_key], ["MiniMax H3-Image (ComfyUI)", c.minimax_image], ["ElevenLabs key", c.voice_api_key], ["MiniMax FL2VA server", c.gpu_render], ["ffmpeg", c.ffmpeg],
  ].map(([l, ok]) => h("li", { class: ok ? "" : "no" }, `${ok ? "✓" : "✗"} ${l}`)) : []));
}
function renderAll() {
  renderRail();
  document.querySelectorAll(".stage").forEach(el => el.classList.toggle("active", Number(el.dataset.stage) === state.step));
  [stage1, stage2, stage3, stage4, stage5][state.step - 1]();
}
const head = (n, title, text) => h("div", { class: "stage-head" },
  h("div", {}, h("span", { class: "stage-kicker" }, `Step 0${n}`), h("h2", {}, title), h("p", {}, text)));
const needProject = () => h("div", { class: "empty-state" }, "Save a storyboard (step 1) or open a project first.");
const logBox = () => state.log ? h("pre", { class: "log" }, state.log) : null;

// ------------------------------------------------------------------ step 1: storyboard
function stage1() {
  const root = $("#stage1");
  if (!state.draft && state.defaults) state.draft = JSON.parse(JSON.stringify(state.defaults.example));
  const d = state.draft;
  if (!d) { swap(root, h("div", { class: "empty-state" }, "Loading…")); return; }
  const picker = h("select", { id: "projPicker" }, h("option", { value: "" }, "Choose a project…"));
  api("/projects").then(rows => {
    picker.replaceChildren(h("option", { value: "" }, rows.length ? "Choose a project…" : "No saved projects"),
      ...rows.map(r => h("option", { value: r.project_id, selected: r.project_id === state.id }, `${r.project_id} · ${r.scenes} scene(s)`)));
  }).catch(() => {});
  swap(root, 
    head(1, "Storyboard", "Hand-written for now (the Director layer will fill this in). Describe each scene to have its frames generated, or bring your own frames and video prompts and skip straight to rendering."),
    h("div", { class: "panel" }, h("div", { class: "field" }, h("label", {}, "Open a saved project"),
      h("div", { class: "input-action" }, picker,
        h("button", { class: "button secondary", onclick: () => picker.value && setProject(picker.value) }, "Open")))),
    castPanel(d),
    aiPanel(d),
    voicePanel(d),
    h("div", { class: "panel" }, h("h3", {}, "New storyboard"),
      h("div", { class: "field" }, h("label", {}, "Style (applied to generated frames and template prompts; may stay empty if every frame and video prompt is yours)"),
        h("textarea", { rows: 3, oninput: e => { d.style = e.target.value; } }, d.style)),
      h("div", { class: "actions", style: "margin-top:12px" },
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.example)); state.draftFor = "example"; renderAll(); } }, "Load example"),
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.sheet_example)); state.draftFor = "example"; renderAll(); } }, "Load example with style sheet"),
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.vox_example)); state.draftFor = "example"; renderAll(); } }, "Load Vox example (15 shots)"),
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.vox_phishing_example)); state.draftFor = "example"; renderAll(); } }, "Load Vox phishing example (15 shots)"))),
    sheetEditor(d),
    ...d.scenes.map((sc, i) => sceneEditor(d, sc, i)),
    h("div", { class: "approval-bar" },
      h("div", { class: "actions" },
        h("button", { class: "button", onclick: () => { d.scenes.push({ id: nextSceneId(d), title: "", start: "", middle: "", end: "", motion_a: "", motion_b: "" }); renderAll(); } }, "+ Add scene"),
        h("button", { class: "button", onclick: () => { d.scenes.push({ id: nextSceneId(d, "shot"), shape: "pair", upload: ["start", "end"], video_prompt_a: "" }); renderAll(); } }, "+ Add shot from my own start and end frames")),
      h("div", { class: "actions" },
        state.id && h("button", { class: "button secondary", disabled: state.working, onclick: updateProject }, `Update project ${state.id}`),
        h("button", { class: "button primary", disabled: state.working, onclick: saveProject }, "Save as new project →"))));
}
// ------------------------------------------------------------------ AI-written storyboard
// Each button asks the server (GPT, see app/frame_slice_ai.py) for one stage and merges the answer into the draft.
// Nothing is saved until "Save as new project".
const AI_STAGES = {
  script: { label: "Script", busy: "Writing the shot list…" },
  style: { label: "Style sheet", busy: "Designing the style and style sheet…" },
  frames: { label: "Frame prompts", busy: "Writing the frame and motion prompts…" },
  lines: { label: "Lines", busy: "Writing the narration and dialogue…" },
  narrator_lines: { label: "Narrator lines only", busy: "Rewriting the narrator's lines…" },
};
const clipSeconds = d => Math.min(10, Math.max(4, Math.round(Number(d.clip_seconds)) || 5));   // one length for the whole project
const aiShots = d => d.scenes.map(({ id, title, beat, kind, voice, motion_a, motion_b, line_a, line_b }) =>
  ({ id, title: title || "", beat: beat || "", kind: kind || "action", voice: voice || "narrator",
     motion_a: motion_a || "", motion_b: motion_b || "", line_a: line_a || "", line_b: line_b || "" }));
const hasContent = d => d.scenes.some(sc => (sc.start || sc.beat || "").trim());
// What the AI stages cost. Each answer says how many tokens it used; they are written to the project's cost log
// (priced by the server) as soon as there is a project, and kept here until the draft is saved.
const fmtUsd = v => v == null ? "unknown" : v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(2)}`;
async function recordUsage(out) {
  if (out.usage) state.aiSpent.push(out.usage);
  return flushUsage(state.id);
}
async function recordedPost(path, body) {
  const out = await post(path, body);
  state.runSpent += out.usage?.cost_usd || 0;
  await recordUsage(out);
  return out;
}
async function flushUsage(id) {
  if (!id || !state.aiSpent.length) return;
  const batch = state.aiSpent.splice(0);
  try {
    const r = await post(`/projects/${id}/ai-usage`, { usage: batch.map(({ stage, model, input_tokens, output_tokens }) => ({ stage, model, input_tokens, output_tokens })) });
    state.status = r.status;
  } catch (e) { state.aiSpent.unshift(...batch); notice(`Could not save the AI cost: ${e.message}`, true); }
}
function aiCostLine() {
  const all = { ...(state.id ? state.status?.ai_cost_by_stage : {}) };
  let unknown = false;
  for (const u of state.aiSpent) { if (u.cost_usd == null) unknown = true; else all[u.stage] = (all[u.stage] || 0) + u.cost_usd; }
  const total = Object.values(all).reduce((a, b) => a + b, 0);
  if (!total && !unknown) return null;
  return h("p", { class: "muted" }, `AI writing cost so far: ${fmtUsd(total)}${unknown ? " + some unpriced" : ""}`,
    Object.keys(all).length > 1 ? ` (${Object.entries(all).map(([k, v]) => `${k} ${fmtUsd(v)}`).join(", ")})` : "",
    state.id ? "" : ". Kept until you save the project.");
}
async function aiStage(stage, d) {
  const a = state.ai, base = { brief: a.brief, audience: a.audience, language: a.language || "English",
    look: d.look || "illustrated", format: isSlides(d) ? "presenter" : a.format,
    clip_seconds: clipSeconds(d), characters: usesLibrary(d) ? libraryCast(d) : [] };
  d.language = base.language; d.format = base.format;   // saved with the project: H3's speech tag and the speakers' gaze depend on them
  const merge = out => out.scenes.forEach(o => { const sc = d.scenes.find(x => x.id === o.id); if (sc) Object.assign(sc, o); });
  if (stage === "script") {
    const o = a.outline;
    if (o && o.chapters.length !== Number(a.scenes))
      throw new Error(`The chapter plan from your document has ${o.chapters.length} chapters but Chapters is ${a.scenes}. Plan the document again, or set Chapters back to ${o.chapters.length}.`);
    const out = await recordedPost("/ai/script", { ...base, scenes: Number(a.scenes), shots_per_scene: Number(a.shots_per_scene), outline: o ? o.chapters : null });
    d.scenes = out.scenes.map(o => ({ start: "", middle: "", end: "", motion_a: "", motion_b: "", ...o }));
    d.cast = out.cast;                           // the script's characters; the style stage builds the sheet from them
  } else if (stage === "style") {
    const out = await recordedPost("/ai/style", { ...base, visual_style: a.visual_style, cast: d.cast || [], shots: aiShots(d).filter(s => s.beat) });
    d.style = out.style; d.sheet = out.sheet;
  } else if (stage === "frames") {
    if (!d.style || !d.sheet) throw new Error("Write the style sheet first: the frame prompts reuse its characters and props.");
    merge(await recordedPost("/ai/frames", { ...base, style: d.style, sheet: d.sheet, shots: aiShots(d) }));
  } else {
    // narrator_lines keeps the characters' lines (already inside lip-synced clips) and rewrites only the narrator's
    merge(await recordedPost("/ai/lines", { ...base, shots: aiShots(d), narrator_only: stage === "narrator_lines" }));
  }
}
async function aiRun(stages, d) {
  if ((state.ai.brief || "").trim().length < 10) { notice("Describe the video first (at least a sentence).", true); return; }
  if (stages.includes("script") && hasContent(d) &&
      !await confirmAction("Writing a new script replaces all current scenes, including their frame prompts and narration.", "Replace")) return;
  return run("Writing with AI", AI_STAGES[stages[0]].busy, async () => {
    state.runSpent = 0;
    for (const st of stages) {
      $("#busyText").textContent = `${AI_STAGES[st].busy} (${stages.indexOf(st) + 1} of ${stages.length}; about a minute each)`;
      await aiStage(st, d);
      state.draftFor ??= state.id ?? "example";   // keep this draft through the refresh that follows
    }
    notice(`${stages.map(s => AI_STAGES[s].label).join(", ")} written for ${fmtUsd(state.runSpent)}. Review and edit below, then save.`);
  });
}
// ------------------------------------------------------------------ source document -> chapter plan
// The document is read once (POST /ai/outline) and cut into exactly the chapters set below; the plan is editable
// and the Script step then writes the shot list around it. Nothing is spent on images or the GPU.
async function planFromSource(d) {
  const a = state.ai;
  if (!a.file && !(a.text || "").trim()) { notice("Choose a document or paste its text first.", true); return; }
  const fd = new FormData();                    // read the form now: run() redraws the page and resets it
  if (a.file) fd.append("file", a.file); else fd.append("text", a.text);
  Object.entries({ focus: a.focus || "", scenes: a.scenes, shots_per_scene: a.shots_per_scene, clip_seconds: clipSeconds(d),
    language: a.language || "English", audience: a.audience || "" }).forEach(([k, v]) => fd.append(k, v));
  if (a.outline && !await confirmAction("Planning again replaces the current chapter plan, including any edits you made to it.", "Replace")) return;
  return run("Reading the document", "Reading the document and planning the chapters (about a minute; a long document takes longer)…", async () => {
    a.outline = await api("/ai/outline", { method: "POST", body: fd });
    await recordUsage(a.outline);
    if (!(a.brief || "").trim()) a.brief = a.outline.brief;
    notice(`Planned ${a.outline.chapters.length} chapters${a.outline.info.condensed ? " (the document was long, so it was condensed first)" : ""} for ${fmtUsd(a.outline.usage?.cost_usd)}. Review them below, then write the script.`);
  });
}
function sourceBlock(d) {
  const a = state.ai, o = a.outline;
  const stale = o && (o.info.scenes !== Number(a.scenes) || o.info.shots_per_scene !== Number(a.shots_per_scene) || o.chapters.length !== Number(a.scenes));
  return h("div", { class: "form-grid" },
    h("div", { class: "field span-2" }, h("label", {}, "Source document (optional): PDF, TXT or MD"),
      a.file ? h("div", { class: "actions" }, h("span", {}, a.file.name),
          h("button", { type: "button", class: "button small", onclick: () => { a.file = null; renderAll(); } }, "Remove"))
        : h("input", { type: "file", accept: ".pdf,.txt,.md", onchange: e => { a.file = e.target.files[0] || null; renderAll(); } })),
    !a.file && h("div", { class: "field span-2" }, h("label", {}, "…or paste the text"),
      h("textarea", { rows: 3, placeholder: "Paste the document here", oninput: e => { a.text = e.target.value; } }, a.text)),
    h("div", { class: "field span-2" }, h("label", {}, "Focus (optional): what to stress, or leave empty to let the AI pick the most important parts"),
      h("textarea", { rows: 2, placeholder: "e.g. only the refund rules, and what changed in 2024", oninput: e => { a.focus = e.target.value; } }, a.focus)),
    h("div", { class: "actions span-2" },
      h("button", { class: "button", disabled: state.working, onclick: () => planFromSource(d),
        title: "Fits the document into exactly the Chapters × Shots set below" }, o ? "Plan the chapters again" : "Read the document and plan the chapters"),
      o && h("button", { class: "button secondary", disabled: state.working, onclick: () => { a.outline = null; renderAll(); } }, "Discard the plan")),
    o && h("div", { class: "span-2" },
      h("p", { class: stale ? "notice error" : "muted" }, stale
        ? `This plan was made for ${o.info.scenes} chapters × ${o.info.shots_per_scene} shots. Chapters or shots changed: plan again.`
        : `Plan for ${o.chapters.length} chapters × ${o.info.shots_per_scene} shots (${2 * clipSeconds(d) * o.info.shots_per_scene} s each). Edit anything, then press Script.`),
      ...o.chapters.map((c, i) => h("div", { class: "panel" },
        h("div", { class: "field" }, h("label", {}, `Chapter ${i + 1}${c.source ? ` (${c.source})` : ""}`),
          h("input", { type: "text", value: c.title, oninput: e => { c.title = e.target.value; } })),
        h("div", { class: "field" }, h("label", {}, "Teaches"),
          h("textarea", { rows: 2, oninput: e => { c.covers = e.target.value; } }, c.covers)),
        h("div", { class: "field" }, h("label", {}, "Facts it carries (one per line; keep the document's numbers)"),
          h("textarea", { rows: Math.max(3, c.points.length), oninput: e => { c.points = e.target.value.split("\n").map(x => x.trim()).filter(Boolean); } }, c.points.join("\n"))))),
      o.left_out.length > 0 && h("details", {}, h("summary", {}, `Left out (${o.left_out.length})`),
        h("ul", {}, ...o.left_out.map(x => h("li", {}, x))))));
}
// Which ElevenLabs voice each speaking character gets. H3 speaks the line and lip-syncs it; the voice step then
// converts that audio into this voice (keeping the timing), so a character sounds the same in every shot.
async function loadVoices() {
  if (state.voices !== undefined || !state.caps?.voice_api_key && !state.defaults?.capabilities?.voice_api_key) return;
  state.voices = null;                                   // loading
  try { state.voices = await api("/voices"); } catch (e) { state.voices = []; state.voicesError = e.message; }
  renderAll();
}
const speakers = d => [...new Set(d.scenes.filter(sc => sc.kind === "speaking" && (sc.voice || "").trim() && sc.voice !== "narrator").map(sc => sc.voice.trim()))];
// The narrator speaks every shot that is not a character speaking on screen.
const hasNarration = d => d.scenes.some(sc => !(sc.kind === "speaking" && (sc.voice || "").trim() && sc.voice !== "narrator"));
let previewAudio = null;                                 // one sample plays at a time
function playPreview(url, button) {
  const same = previewAudio && previewAudio.src === url && !previewAudio.paused;
  if (previewAudio) { previewAudio.pause(); document.querySelectorAll(".voice-play.playing").forEach(b => { b.classList.remove("playing"); b.textContent = "▶"; }); }
  if (same) { previewAudio = null; return; }
  previewAudio = new Audio(url);
  previewAudio.addEventListener("ended", () => { button.classList.remove("playing"); button.textContent = "▶"; });
  button.classList.add("playing"); button.textContent = "■";
  previewAudio.play().catch(() => { button.classList.remove("playing"); button.textContent = "▶"; notice("This sample could not be played.", true); });
}
// A voice you can hear before you pick it: search, play a free sample, press Use.
function voicePicker(d, name, label) {
  d.voices ??= {};
  if (!(Array.isArray(state.voices) && state.voices.length)) {
    return h("div", { class: "field" }, h("label", {}, label),
      h("input", { value: d.voices[name] || "", placeholder: "ElevenLabs voice id",
        oninput: e => { if (e.target.value.trim()) d.voices[name] = e.target.value.trim(); else delete d.voices[name]; } }));
  }
  const chosen = () => state.voices.find(v => v.voice_id === d.voices[name]);
  const current = h("div", { class: "muted" });
  const list = h("div", { class: "voice-list" });
  const query = h("input", { type: "search", placeholder: "Search by name or feel: energetic, calm, British…" });
  const draw = () => {
    const c = chosen();
    current.textContent = c ? `Chosen: ${c.name}` : d.voices[name] ? `Chosen: ${d.voices[name]}` : "No voice chosen yet.";
    const words = query.value.toLowerCase().split(/\s+/).filter(Boolean);
    const lang = (d.language || "en").slice(0, 2).toLowerCase();
    const shown = state.voices.filter(v => (!v.languages?.length || v.languages.includes(lang)) &&
      words.every(w => `${v.name} ${v.gender}`.toLowerCase().includes(w))).slice(0, 40);
    list.replaceChildren(...shown.map(v => h("div", { class: "voice-row" + (v.voice_id === d.voices[name] ? " chosen" : "") },
      h("button", { class: "button secondary voice-play", type: "button", disabled: !v.preview_url, title: v.preview_url ? "Hear a sample" : "No sample available",
        onclick: e => playPreview(v.preview_url, e.currentTarget) }, "▶"),
      h("span", { class: "voice-name" }, `${v.name} · ${v.gender}`),
      h("button", { class: "button", type: "button", onclick: () => { d.voices[name] = v.voice_id; draw(); } },
        v.voice_id === d.voices[name] ? "Chosen" : "Use"))),
      shown.length ? null : h("p", { class: "muted" }, "No voice matches."));
  };
  query.addEventListener("input", draw);
  draw();
  return h("div", { class: "field span-2" }, h("label", {}, label), current, query, list);
}
function voicePanel(d) {
  const names = speakers(d), narrated = hasNarration(d);
  if (!names.length && !narrated) return null;
  loadVoices();
  return h("div", { class: "panel" }, h("h3", {}, "Voices"),
    h("p", { class: "muted" }, "Press ▶ to hear a voice, then Use to pick it. Each speaking character keeps one voice in every shot they speak; the narrator voices the other shots. " +
      (state.voices === null ? "Loading your voices…" : state.voicesError ? `Voice list unavailable (${state.voicesError}); paste a voice id instead.` : "")),
    h("div", { class: "form-grid" },
      narrated && voicePicker(d, "narrator", "Narrator voice"),
      ...names.map(n => voicePicker(d, n, `Voice for ${n}`))));
}
// The character library: real photographs the video keeps exactly. Picked characters go to the AI as a fixed
// cast, and their photos are attached to every start frame they appear in.
async function loadCharacters() {
  if (state.characters !== undefined) return;
  state.characters = null;                               // loading
  try { state.characters = await api("/characters"); } catch (e) { state.characters = []; state.charactersError = e.message; }
  renderAll();
}
// Realistic videos may cast up to 3 real people; a presentation ("slides") has exactly one: its presenter.
const isSlides = d => d.look === "slides";
const usesLibrary = d => d.look === "realistic" || isSlides(d);
const castName = c => c.name || c.char_id.replace(/^char_/, "").split("_")[0].replace(/^./, m => m.toUpperCase());
const libraryCast = d => Object.entries(d.library || {}).map(([name, id]) => ({ name,
  description: state.characters?.find(c => c.char_id === id)?.description || "" }));
function castPanel(d) {
  if (!usesLibrary(d)) return null;
  loadCharacters();
  d.library ??= {};
  const list = (state.characters || []).filter(c => c.tags.includes("realism"));
  const chosen = id => Object.values(d.library).includes(id);
  const toggle = c => {
    const name = castName(c);
    if (chosen(c.char_id)) delete d.library[name];
    else if (isSlides(d)) d.library = { [name]: c.char_id };            // one presenter: choosing another replaces
    else if (Object.keys(d.library).length >= 3) { notice("A video can cast at most 3 characters.", true); return; }
    else d.library[name] = c.char_id;
    renderAll();
  };
  const lead = isSlides(d)
    ? "Pick the presenter: one real person, shown chest-up in a round bubble in the bottom-right corner of every slide, keeping the exact face, hair and clothes of their photo. "
    : "Pick the real people who appear in the video (up to 3). Each keeps the exact face, hair and clothes of their photo in every shot. ";
  return h("div", { class: "panel" }, h("h3", {}, isSlides(d) ? "Presenter from your character library" : "Cast from your character library"),
    h("p", { class: "muted" }, lead +
      (state.characters === null ? "Loading the library…" : state.charactersError ? `Library unavailable (${state.charactersError}).` :
        !list.length ? "No realistic characters in the library." : isSlides(d) ? "A presentation needs one." : "Pick none to let the AI draw the cast instead.")),
    h("div", { class: "cast-grid" }, ...list.map(c => h("button", { type: "button", class: "cast-card" + (chosen(c.char_id) ? " chosen" : ""),
      title: c.description, onclick: () => toggle(c) },
      h("img", { src: c.image_url, alt: castName(c), loading: "lazy" }),
      h("span", {}, castName(c) + (chosen(c.char_id) ? " ✓" : ""))))));
}
function aiPanel(d) {
  const a = state.ai;
  const text = (k, label, rows, ph) => h("div", { class: "field span-2" }, h("label", {}, label),
    h("textarea", { rows, placeholder: ph, oninput: e => { a[k] = e.target.value; } }, a[k]));
  const input = (k, label, type = "text", extra = {}) => h("div", { class: "field" }, h("label", {}, label),
    h("input", { type, value: a[k], ...extra, oninput: e => { a[k] = e.target.value; } }));
  const select = (label, value, options, onchange) => h("div", { class: "field" }, h("label", {}, label),
    h("select", { onchange: e => onchange(e.target.value) }, ...options.map(([v, l]) => h("option", { value: v, selected: v === value }, l))));
  const btn = (stage, hint) => h("button", { class: "button", disabled: state.working, title: hint, onclick: () => aiRun([stage], d) }, AI_STAGES[stage].label);
  return h("div", { class: "panel" }, h("h3", {}, "Describe your video — the AI writes the storyboard"),
    h("p", { class: "muted" }, "Say what the video is about and what it should explain. GPT writes the script, style sheet, frame prompts and spoken lines below; you review and edit, then save. Nothing is spent on images or the GPU here."),
    sourceBlock(d),
    h("div", { class: "form-grid" },
      text("brief", "What should the video explain?", 4, "e.g. A video for new employees about spotting phishing emails: check the sender, hover over links, don't trust urgency, report it."),
      select("Look", d.look || "illustrated", [["illustrated", "Illustrated (flat collage, icons)"], ["realistic", "Realistic (real people and places)"],
        ["slides", "Presentation (slides explained by a presenter)"]],
        v => { d.look = v; if (v === "slides" && Object.keys(d.library || {}).length > 1) d.library = Object.fromEntries(Object.entries(d.library).slice(0, 1)); renderAll(); }),
      !isSlides(d) && select("Who speaks?", a.format, [["narrated", "A narrator only"], ["presenter", "A presenter on screen, plus narration"], ["dialogue", "Characters talking to each other"]],
        v => { a.format = v; renderAll(); }),
      input("audience", "Audience (optional)"), input("language", "Spoken language"),
      input("scenes", "Chapters", "number", { min: 1, max: 8 }),
      input("shots_per_scene", `Shots per chapter (${2 * clipSeconds(d)} s each)`, "number", { min: 1, max: 5 }),
      h("div", { class: "field" }, h("label", {}, "Seconds per clip (4–10; a shot is two clips)"),
        h("input", { type: "number", min: 4, max: 10, step: 1, value: clipSeconds(d),
          title: "Rendering, narration, dialogue length and the final cut all follow this. Re-render clips after changing it.",
          onchange: e => { d.clip_seconds = Number(e.target.value); renderAll(); } })),
      text("visual_style", "Extra visual direction (optional; each look has a default)", 2, "e.g. warm watercolor children's book, or: bright modern office, natural daylight")),
    aiCostLine(),
    h("div", { class: "approval-bar" },
      h("div", { class: "actions" },
        btn("script", "Step 1: the shot list"), btn("style", "Step 2: style and style sheet"),
        btn("frames", "Step 3: needs the script and style sheet"), btn("lines", "Step 4: needs the frame prompts"),
        btn("narrator_lines", "Rewrite only the narrator's lines; character lines and all frames and clips stay valid")),
      h("button", { class: "button primary", disabled: state.working, onclick: () => aiRun(["script", "style", "frames", "lines"], d) }, "Generate everything")));
}
const nextSceneId = (d, prefix = "scene") => {
  let n = d.scenes.length + 1;
  while (d.scenes.some(sc => sc.id === `${prefix}${String(n).padStart(2, "0")}`)) n++;
  return `${prefix}${String(n).padStart(2, "0")}`;
};
const PHASE_LABEL = { start: "Start frame", middle: "Middle frame", end: "End frame" };
function sceneEditor(d, sc, i) {
  const pair = sc.shape === "pair";
  const frames = pair ? ["start", "end"] : ["start", "middle", "end"];
  const up = sc.upload || [];
  const field = (k, label, rows) => h("div", { class: `field${rows > 1 ? " span-2" : ""}` }, h("label", {}, label),
    rows > 1 ? h("textarea", { rows, oninput: e => { sc[k] = e.target.value; } }, sc[k] || "")
      : h("input", { value: sc[k] || "", oninput: e => { sc[k] = e.target.value; } }));
  return h("div", { class: "scene-edit" },
    h("header", {}, h("h4", {}, `${pair ? "Shot" : "Scene"} ${i + 1}`),
      h("button", { class: "button small danger", disabled: d.scenes.length < 2, onclick: () => { d.scenes.splice(i, 1); renderAll(); } }, "Remove")),
    h("div", { class: "form-grid" },
      h("div", { class: "field" }, h("label", {}, "Id (letters, digits, _ -)"), h("input", { value: sc.id, oninput: e => { sc.id = e.target.value.trim(); } })),
      field("title", "Title (review label only)", 1),
      field("beat", "Script: what this shot teaches and shows (written by the AI; used to write the frames and narration)", 2),
      h("div", { class: "field" }, h("label", {}, "Shot kind"),
        h("select", { onchange: e => { sc.kind = e.target.value; if (sc.kind !== "speaking") sc.voice = "narrator"; renderAll(); } },
          ...[["action", "Action (narrator speaks)"], ["visual", "Visual (narrator speaks)"], ["speaking", "Speaking (a character speaks on screen)"]]
            .map(([v, l]) => h("option", { value: v, selected: (sc.kind || "action") === v }, l)))),
      h("div", { class: "field" }, h("label", {}, "Voice (narrator, or the speaking character's name)"),
        h("input", { value: sc.voice || "narrator", oninput: e => { sc.voice = e.target.value.trim(); } })),
      Object.keys(d.library || {}).length > 0 && !isSlides(d) && h("div", { class: "field" }, h("label", {}, "Library characters in the start frame (comma separated)"),
        h("input", { value: (sc.characters || []).join(", "), placeholder: Object.keys(d.library).join(", "),
          oninput: e => { sc.characters = e.target.value.split(",").map(x => x.trim()).filter(Boolean); } })),
      field("line_a", "Line, first half (spoken over start → middle)", 2),
      field("line_b", "Line, second half (spoken over middle → end)", 2),
      h("div", { class: "field span-2" },
        h("label", { class: "muted" }, h("input", { type: "checkbox", checked: pair, style: "width:auto;margin-right:8px",
          onchange: e => { if (e.target.checked) { sc.shape = "pair"; sc.upload = ["start", "end"]; } else { delete sc.shape; } renderAll(); } }),
          "Only a start and an end frame (one clip). For animating frames you already have."),
        h("div", { class: "actions", style: "margin-top:8px" }, h("span", { class: "muted" }, "Frames I will upload myself:"),
          ...frames.map(p => h("label", { class: "muted" }, h("input", { type: "checkbox", checked: up.includes(p), disabled: pair,
            style: "width:auto;margin:0 6px 0 10px", onchange: e => { sc.upload = frames.filter(f => f === p ? e.target.checked : up.includes(f)); renderAll(); } }), PHASE_LABEL[p])))),
      ...frames.filter(p => !up.includes(p)).map(p => field(p, `${PHASE_LABEL[p]} description (generated)`, 3)),
      ...(pair ? [] : [field("motion_a", "Motion: start → middle (used to generate frames, and the video prompt unless you write your own)", 2),
                       field("motion_b", "Motion: middle → end", 2)]),
      field("video_prompt_a", pair ? "Video prompt: start → end (required, sent to the model exactly as written)" : "Own video prompt, start → middle (optional, sent exactly as written)", 3),
      ...(pair ? [] : [field("video_prompt_b", "Own video prompt, middle → end (optional)", 3)])));
}
function cleanDraft() {
  const d = JSON.parse(JSON.stringify(state.draft));
  d.scenes.forEach(sc => {
    for (const k of ["video_prompt_a", "video_prompt_b"]) if (!(sc[k] || "").trim()) delete sc[k];
    if (!sc.upload || !sc.upload.length) delete sc.upload;
    if (sc.shape === "pair") for (const k of ["middle", "motion_a", "motion_b", "video_prompt_b"]) delete sc[k];
    else delete sc.shape;
    for (const k of ["title", "start", "middle", "end", "motion_a", "motion_b", "beat", "line_a", "line_b"]) if (sc[k] === "") delete sc[k];
    if (sc.kind === "action") delete sc.kind;           // the default
    if (!sc.voice || sc.voice === "narrator") delete sc.voice;
  });
  d.style = (d.style || "").trim();
  d.clip_seconds = clipSeconds(d);
  for (const k of ["brief", "audience", "visual_style"]) { const v = (state.ai[k] || "").trim(); if (v) d[k] = v; else delete d[k]; }
  if (d.voices && !Object.keys(d.voices).length) delete d.voices;
  if (!usesLibrary(d) || !Object.keys(d.library || {}).length) { delete d.library; d.scenes.forEach(sc => delete sc.characters); }
  delete d.cast;                                   // authoring helper only: the sheet's characters carry it on
  return d;
}
async function updateProject() {
  if (!await confirmAction(`Replace the storyboard of ${state.id}?\nFrames and clips already on disk are kept (matched by scene id); clips are not re-rendered unless you tick “replace” when rendering.`, "Update")) return;
  return run("Updating", "Validating storyboard…", async () => {
    const out = await send("PUT", `/projects/${state.id}`, cleanDraft());
    state.draft = JSON.parse(JSON.stringify(out.manifest)); state.draftFor = state.id;
    notice("Project updated.");
  });
}
const lines = v => v.split("\n").map(x => x.trim()).filter(Boolean);
function sheetEditor(d) {
  const on = !!d.sheet;
  const listField = (k, label, span) => h("div", { class: `field${span ? " span-2" : ""}` }, h("label", {}, label),
    h("textarea", { rows: 4, oninput: e => { d.sheet[k] = lines(e.target.value); } }, (d.sheet[k] || []).join("\n")));
  return h("div", { class: "panel" }, h("h3", {}, "Style sheet (optional)"),
    h("label", { class: "muted" }, h("input", { type: "checkbox", checked: on, style: "width:auto;margin-right:8px",
      onchange: e => { d.sheet = e.target.checked ? { palette: "", characters: [], props: [], backgrounds: [] } : undefined; renderAll(); } }),
      "Generate one reference page first (palette, characters, props) and build every start frame from it, so scenes share a look and can be generated in parallel."),
    on && h("div", { class: "form-grid", style: "margin-top:12px" },
      h("div", { class: "field span-2" }, h("label", {}, "Palette (colors and background tints, as text)"),
        h("textarea", { rows: 2, oninput: e => { d.sheet.palette = e.target.value; } }, d.sheet.palette || "")),
      listField("characters", "Characters (one per line)", false), listField("props", "Props (one per line)", false),
      listField("backgrounds", "Backgrounds or tints (one per line)", true)));
}
function saveProject() {
  return run("Saving", "Validating storyboard…", async () => {
    const out = await post("/projects", cleanDraft());
    await flushUsage(out.project_id);
    state.draftFor = null;
    setProject(out.project_id);
    notice(`Project ${out.project_id} saved.`);
  });
}

// ------------------------------------------------------------------ shared pieces
function sceneSelect(id) {
  return h("select", { id }, h("option", { value: "" }, "All scenes"),
    ...state.manifest.scenes.map(s => h("option", { value: s.id }, s.id)));
}
const sceneArg = id => { const v = $(id)?.value; return v ? [v] : []; };

// ------------------------------------------------------------------ step 2: frames
function stage2() {
  const root = $("#stage2");
  if (!state.id || !state.manifest) { swap(root, head(2, "Frames", ""), needProject()); return; }
  const missing = state.status.scenes.reduce((n, s) => n + Object.entries(s.frames).filter(([p, v]) => !v && !s.upload.includes(p)).length, 0);
  const awaiting = state.status.scenes.reduce((n, s) => n + Object.entries(s.frames).filter(([p, v]) => !v && s.upload.includes(p)).length, 0);
  const engineName = e => e === "gpt_minimax" ? "the OpenAI image API (start frames) and MiniMax H3-Image (middle and end frames)" : "the OpenAI image API";
  const doFrames = async execute => {
    // read the form before run() redraws the page: a redraw puts every field back to its default
    const form = { replace: $("#fsReplace").checked, scene: sceneArg("#fsScene"), image_quality: $("#fsQuality").value, workers: Number($("#fsWorkers").value),
      frame_engine: $("#fsEngine").value, ...minimaxSettings() };
    const replace = form.replace;
    if (execute && !await confirmAction(replace
      ? `Delete the selected scenes' existing frames and generate them all again with ${engineName(form.frame_engine)}?\nThis spends credits. Clips already rendered stay as they are, so render them again with “replace” too.`
      : `Generate ${missing} missing frame(s) with ${engineName(form.frame_engine)}?\nThis spends credits. Existing frames are kept.`, replace ? "Replace" : "Generate")) return;
    return run(execute ? "Generating frames" : "Planning frames", "Each frame is one image call; start → middle → end run in order…", async () => {
      const stop = execute ? await trackProgress("frames", "frames ready", form.scene) : () => {};
      try {
      const out = await post(`/projects/${state.id}/frames`, { execute, ...form });
      state.log = out.log;
      } finally { stop(); }
    });
  };
  const sh = state.status.sheet;
  const sheetGate = sh.configured && !sh.exists && state.status.scenes.some(sc => !sc.upload.includes("start") && !sc.frames.start);
  const anyFrame = state.status.scenes.some(sc => Object.values(sc.frames).some(Boolean));
  const doSheet = async (execute, replace = false) => {
    const image_quality = $("#shQuality").value;       // read before run() redraws the page
    if (execute && !await confirmAction(replace ? "Replace the style sheet with a new one?\nThis is one paid image call." : "Generate the style sheet with the OpenAI image API?\nThis is one paid image call.", "Generate")) return;
    return run(execute ? "Generating style sheet" : "Planning style sheet", "One image call…", async () => {
      const out = await post(`/projects/${state.id}/sheet`, { execute, replace, image_quality });
      state.log = out.log;
    });
  };
  const sheetPanel = !sh.configured ? null : h("div", { class: "panel" }, h("h3", {}, "Style sheet"),
    h("p", { class: "muted" }, "One reference page with the palette, characters and props. Review it: every scene's start frame is generated from it, so fix the sheet before generating frames."),
    sh.exists ? (state.showSheet
        ? h("a", { href: media("images/style_sheet.png"), target: "_blank" }, h("img", { src: media("images/style_sheet.png"), alt: "style sheet", style: "width:100%;border-radius:12px;border:1px solid var(--line)" }))
        : h("div", { class: "empty-state" }, "Style sheet not loaded ", h("button", { class: "button small", onclick: () => { state.showSheet = true; renderAll(); } }, `Show it${megabytes(["images/style_sheet.png"])}`)))
      : h("div", { class: "empty-state" }, "Not generated yet"),
    h("div", { class: "approval-bar" },
      h("div", { class: "field", style: "max-width:160px" }, h("label", {}, "Quality"),
        h("select", { id: "shQuality" }, ...["high", "medium", "low"].map(q => h("option", { value: q }, q)))),
      h("div", { class: "actions" },
        h("button", { class: "button secondary", disabled: state.working, onclick: () => doSheet(false) }, "Preview plan"),
        !sh.exists && h("button", { class: "button primary", disabled: state.working || !state.caps.image_api_key, onclick: () => doSheet(true) }, "Generate sheet (paid)"),
        sh.exists && h("button", { class: "button danger", disabled: state.working || anyFrame || !state.caps.image_api_key,
          title: anyFrame ? "Frames already exist from this sheet" : "", onclick: () => doSheet(true, true) }, "Replace sheet (paid)"))));
  swap(root, 
    head(2, "Frames", "Start → middle → end per scene. The middle is an edit of the start; the end is an edit of the middle. With a style sheet, every start frame is generated from it, and scenes run in parallel. Review every frame before spending GPU time."),
    sheetPanel,
    h("div", { class: "panel" }, h("div", { class: "metric-row" },
      h("div", {}, h("span", {}, "Scenes with all 3 frames"), h("strong", {}, `${state.status.frames_done} / ${state.status.scenes.length}`)),
      h("div", {}, h("span", {}, "Frames still to generate"), h("strong", {}, missing)),
      h("div", {}, h("span", {}, "Waiting for your uploads"), h("strong", {}, awaiting))),
      h("div", { class: "form-grid" },
        h("div", { class: "field" }, h("label", {}, "Scene"), sceneSelect("fsScene")),
        h("div", { class: "field" }, h("label", {}, "Image quality"),
          h("select", { id: "fsQuality" }, ...["medium", "low", "high"].map(q => h("option", { value: q }, q)))),
        h("div", { class: "field" }, h("label", {}, "Frame engine"),
          h("select", { id: "fsEngine" },
            h("option", { value: "gpt" }, "GPT image (all frames)"),
            h("option", { value: "gpt_minimax", disabled: !state.caps.minimax_image }, state.caps.minimax_image ? "GPT + MiniMax H3 (middle/end frames)" : "GPT + MiniMax H3 (ComfyUI not reachable)"))),
        h("div", { class: "field" }, h("label", {}, "MiniMax frame size"),
          h("select", { id: "fsMp" }, ...MINIMAX_SIZES.map(([mp, label]) => h("option", { value: mp, selected: mp === 4 }, label)))),
        h("div", { class: "field" }, h("label", {}, "MiniMax steps (official 6)"), h("input", { id: "fsSteps", type: "number", min: 1, max: 100, value: 6 })),
        h("div", { class: "field" }, h("label", {}, "MiniMax CFG (official 1)"), h("input", { id: "fsCfg", type: "number", min: 0, max: 20, step: 0.1, value: 1 })),
        h("div", { class: "field" }, h("label", {}, "MiniMax seed"), h("input", { id: "fsSeed", type: "number", min: 0, value: 900 })),
        h("div", { class: "field span-2" }, h("label", { class: "muted" }, h("input", { id: "fsEnhance", type: "checkbox", checked: true, style: "width:auto;margin-right:8px" }),
          "MiniMax only: let its prompt writer look at the frame and write the edit prompt (slower; unticked sends the plain instruction). These MiniMax settings apply to “Generate frames” and to every Regenerate button below. The model is distilled for 6 steps at CFG 1; sizes above 1 MP are not checked for noise on edits yet.")),
        h("div", { class: "field" }, h("label", {}, "Scenes at the same time (1–8)"),
          h("input", { id: "fsWorkers", type: "number", min: 1, max: 8, value: 4 })),
        h("div", { class: "field span-2" }, h("label", { class: "muted" }, h("input", { id: "fsReplace", type: "checkbox", style: "width:auto;margin-right:8px" }),
          "Replace existing frames of the selected scenes (use this to regenerate them; applies only when you generate, not on preview). Rendered clips are not touched"))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview is free. Generating calls gpt-image-2 once per missing frame (with the MiniMax engine, only for start frames)."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working, onclick: () => doFrames(false) }, "Preview plan"),
          h("button", { class: "button primary", disabled: state.working || !(missing || anyFrame) || !state.caps.image_api_key || sheetGate, onclick: () => doFrames(true) },
            !state.caps.image_api_key ? "No image API key" : sheetGate ? "Generate the style sheet first" : "Generate frames (paid)"))), logBox()),
    ...state.manifest.scenes.map((sc, i) => {
      const st = state.status.scenes[i];
      const phases = Object.keys(st.frames);
      const shown = loadedScenes().has(sc.id), rels = phases.filter(p => st.frames[p]).map(p => `images/${sc.id}_${p}.png`);
      return h("div", { class: "panel" },
        h("h3", {}, `${sc.id} — ${sc.title || ""}`),
        rels.length > 0 && h("div", { class: "actions" }, shown
          ? h("button", { class: "button small", onclick: () => { loadedScenes().delete(sc.id); renderAll(); } }, "Hide images")
          : h("button", { class: "button small primary", onclick: () => { showImages(sc.id); renderAll(); } }, `Load images${megabytes(rels)}`)),
        h("div", { class: "frames3", style: `grid-template-columns:repeat(${phases.length},1fr)` }, ...phases.map(p => h("figure", {},
          st.frames[p] ? (shown ? h("a", { href: media(`images/${sc.id}_${p}.png`), target: "_blank" }, h("img", { src: media(`images/${sc.id}_${p}.png`), alt: `${sc.id} ${p}`, decoding: "async" }))
              : h("div", { class: "missing" }, "Image not loaded"))
            : h("div", { class: "missing" }, st.upload.includes(p) ? "Waiting for your upload" : "Not generated"),
          h("figcaption", { class: "fig-cap" }, h("span", {}, PHASE_LABEL[p], st.upload.includes(p) ? " · yours" : ""),
            !st.upload.includes(p) && h("button", { class: "button small", disabled: state.working || !state.caps.image_api_key || (p !== "start" && !state.caps.minimax_image),
              title: p === "start" ? "Draw this frame again with GPT" : state.caps.minimax_image ? "Draw this frame again with MiniMax H3-Image, as an edit of the frame before it" : "MiniMax H3-Image: ComfyUI is not reachable",
              onclick: () => regenerateFrame(sc.id, p, st.frames[p]) }, st.frames[p] ? "Regenerate" : "Generate"),
            // a start frame can also be changed in place: GPT gets the current picture and only the change you describe
            p === "start" && st.frames.start && !st.upload.includes("start") && h("button", { class: "button small", disabled: state.working || !state.caps.image_api_key,
              title: "Change this picture with GPT: it is attached as the reference and only your change is applied (Regenerate starts something new)",
              onclick: () => editFrame(sc.id) }, "Edit image"),
            h("label", { class: `button small${state.working ? " disabled" : ""}` }, st.frames[p] ? "Replace" : "Upload",
              h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", style: "display:none", disabled: state.working,
                onchange: e => e.target.files[0] && uploadFrame(sc.id, p, e.target.files[0]) })))))),
        h("div", { class: "actions" }, sceneRenderButton(sc, st)),
        // what each generated frame is told, editable: the start frame's GPT prompt, and for a middle/end frame the
        // prompt MiniMax is really given (written by its prompt writer from the frame before; empty until then)
        ...phases.filter(p => !st.upload.includes(p)).map(p => {
          const fp = state.framePrompts?.[sc.id]?.[p];
          if (!fp) return null;
          const edit = p !== "start", written = edit ? (fp.minimax ?? "") : fp.prompt, key = draftKey(sc.id, p);
          const before = p === "middle" ? "start" : "middle";
          const box = h("textarea", { rows: edit ? 12 : 9, spellcheck: "false", disabled: !!fp.error,
            placeholder: edit ? "Not written yet. MiniMax's prompt writer writes it from the frame before when this frame is generated; press “Write it now” to read it first." : "",
            oninput: e => { state.frameDrafts[key] = e.target.value; reset.disabled = e.target.value === written; } }, state.frameDrafts[key] ?? written);
          const reset = h("button", { class: "button small", disabled: (state.frameDrafts[key] ?? written) === written,
            onclick: () => { delete state.frameDrafts[key]; box.value = written; reset.disabled = true; } }, edit ? "Reset to the last prompt" : "Reset to the written prompt");
          const write = edit && h("button", { class: "button small",
            disabled: state.working || !state.caps.minimax_image || !st.frames[before],
            title: !st.frames[before] ? `The ${before} frame does not exist yet: the prompt is written by looking at it` : "Look at the frame before it and write the prompt MiniMax would get (draws nothing)",
            onclick: () => writePrompt(sc.id, p) }, written ? "Write it again" : "Write it now");
          const change = edit ? null : h("div", { class: "field" }, h("label", {}, "Edit this image: what should change? (press Edit image on the frame above)"),
            h("textarea", { id: `fsEdit_${sc.id}`, rows: 2, spellcheck: "false", placeholder: "e.g. make the jacket blue and remove the plant",
              oninput: e => { state.frameEdits[key] = e.target.value; } }, state.frameEdits[key] ?? ""));
          return h("details", { class: "motion", id: `fsDetails_${sc.id}_${p}`, open: edit && !!written },
            h("summary", {}, h("b", {}, edit ? `Prompt sent to MiniMax — ${PHASE_LABEL[p].toLowerCase()}` : `${PHASE_LABEL[p]} frame prompt`), edit ? " — an edit of the frame before it" : " — GPT"),
            fp.error ? h("pre", { class: "log" }, `Cannot be built: ${fp.error}`) : h("div", {},
              h("p", { class: "muted" }, edit ? "Exactly what MiniMax is given, with every character, object and background tagged. Change it and press Regenerate on the frame above: what is in this box is sent as it is. Empty: it is written from the frame before when the frame is generated."
                : "GPT prompt. Change it, then press Regenerate on the frame above. The numbered “Image n” lines point at the attached pictures: keep them."),
              box, h("div", { class: "actions" }, write, reset), change,
              edit && h("details", {}, h("summary", { class: "muted" }, "Instruction the prompt writer starts from, and the GPT prompt (used when the frame engine is GPT)"),
                h("pre", { class: "log" }, `${fp.edit}\n\n— GPT prompt —\n${fp.prompt}`))));
        }),
        // the prompt the server will really send to H3 (built by the render's own function), dialogue included
        ...Object.keys(st.clips).map(k => {
          const vp = state.videoPrompts?.[sc.id]?.[k], line = (sc[`line_${k}`] || "").trim();
          return h("details", { class: "motion" },
            h("summary", {}, h("b", {}, `Video prompt ${k.toUpperCase()}`),
              sc.kind === "speaking" ? ` — ${sc.voice} says: “${line || "(no line yet)"}”` : ""),
            h("pre", { class: "log" }, vp?.error ? `Cannot be built: ${vp.error}` : vp?.prompt || ""));
        }));
    }));
}
// MiniMax frame sizes at a 16:9 frame (the shape of each edit follows the frame before it)
const MINIMAX_SIZES = [[1, "1 MP · 1312×736"], [4, "4 MP · 2848×1600 (default)"], [8, "8 MP · 3872×2176"], [16, "16 MP · 5632×3168"], [24, "24 MP · 6656×3744"]];
// read the MiniMax fields before run() redraws the page: a redraw puts every field back to its default
const minimaxSettings = () => ({ minimax_megapixels: Number($("#fsMp").value), minimax_steps: Number($("#fsSteps").value),
  minimax_cfg: Number($("#fsCfg").value), minimax_seed: Number($("#fsSeed").value), minimax_enhance: $("#fsEnhance").checked });
const draftKey = (sid, phase) => `${state.id}/${sid}/${phase}`;
function regenerateFrame(sid, phase, exists) {
  const mini = phase !== "start";
  const fp = state.framePrompts?.[sid]?.[phase], draft = state.frameDrafts[draftKey(sid, phase)];
  const shown = draft ?? (mini ? fp?.minimax ?? "" : fp?.prompt);                   // what the box holds: the MiniMax prompt is sent as it is
  const body = { image_quality: $("#fsQuality").value, ...minimaxSettings(),
    prompt: mini ? (shown || "") : (draft != null && draft !== fp?.prompt ? draft : "") };   // read before run() redraws the page
  return confirmAction(`${exists ? "Draw" : "Generate"} the ${phase} frame of ${sid} ${exists ? "again " : ""}with ${mini ? "MiniMax H3-Image, as an edit of the frame before it" : "GPT image"}?\n`
    + (exists ? "The current frame is replaced (kept if this fails). " : "") + "The frames after it and any rendered clips are not touched, so render again if they should follow.", "Regenerate")
    .then(ok => ok && (showImages(sid), run("Regenerating frame", `${sid} ${phase}…`, async () => {
      const out = await post(`/projects/${state.id}/frames/${sid}/${phase}/regenerate`, body);
      state.log = out.log;
    })));
}
// Edit image (start frame): GPT gets the current start frame as its reference and only the change you wrote
function editFrame(sid) {
  const key = draftKey(sid, "start"), instruction = (state.frameEdits[key] || "").trim(), quality = $("#fsQuality").value;   // read before run() redraws
  if (!instruction) {
    const box = document.getElementById(`fsEdit_${sid}`);
    if (box) { document.getElementById(`fsDetails_${sid}_start`).open = true; box.focus(); }
    notice("Write what should change in the “Edit this image” box under the scene, then press Edit image again.", true);
    return;
  }
  return confirmAction(`Edit the start frame of ${sid} with GPT image?\nThe current picture is the reference and only your change is applied; it is replaced (kept if this fails). `
    + "The frames after it and any rendered clips are not touched, so render again if they should follow. This is one paid image call.", "Edit")
    .then(ok => ok && (showImages(sid), run("Editing frame", `${sid} start…`, async () => {
      const out = await post(`/projects/${state.id}/frames/${sid}/start/edit`, { instruction, image_quality: quality });
      state.log = out.log;
    })));
}
function writePrompt(sid, phase) {
  delete state.frameDrafts[draftKey(sid, phase)];
  return run("Writing the MiniMax prompt", `${sid} ${phase}: the prompt writer is looking at the frame before it…`, async () => {
    await post(`/projects/${state.id}/frames/${sid}/${phase}/minimax-prompt`, {});
  });
}
function uploadFrame(sid, phase, file) {
  showImages(sid);
  return run("Uploading", `${sid} ${phase}…`, async () => {
    const fd = new FormData();
    fd.append("file", file);
    const out = await api(`/projects/${state.id}/frames/${sid}/${phase}`, { method: "POST", body: fd });
   
    notice(`Saved ${out.saved} (${out.size[0]}x${out.size[1]}).`);
  });
}

// ------------------------------------------------------------------ step 3: render
// The render settings live in state, so a scene can be rendered from the Frames step with the same resolution, steps and seed
const renderCfg = () => state.renderCfg ??= { resolution: state.defaults.script_defaults.resolution, steps: state.defaults.script_defaults.steps, seed: 900 };
// Render one scene only (both its clips); clips it already has are replaced, because you are reworking it
function renderScene(sid) {
  const st = state.status.scenes.find(x => x.id === sid), have = Object.values(st.clips).filter(Boolean).length, cfg = { ...renderCfg() };
  return confirmAction(`Render ${sid} with MiniMax H3 on the GPU box?\n${have ? `Its ${have} existing clip(s) are replaced; the voice, narration and sound effects made from them must be made again. ` : ""}Other scenes are not touched. This takes minutes per clip.`, "Render")
    .then(ok => ok && run("Rendering " + sid, "This is the slow step: minutes per clip.", async () => {
      const stop = await trackProgress("clips", "clips rendered", [sid]);
      try {
        const out = await post(`/projects/${state.id}/render`, { execute: true, scene: [sid], replace: have > 0, ...cfg });
        state.log = out.log;
      } finally { stop(); }
    }));
}
const sceneRenderButton = (sc, st) => {
  const framesReady = Object.values(st.frames).every(Boolean);
  return h("button", { class: "button primary", disabled: state.working || !framesReady || !state.caps.gpu_render,
    title: !framesReady ? "This scene needs all its frames first" : !state.caps.gpu_render ? "No reachable MiniMax server" : "Render only this scene's clips",
    onclick: () => renderScene(sc.id) }, Object.values(st.clips).some(Boolean) ? "Re-render this scene's clips (GPU)" : "Render this scene's clips (GPU)");
};
function stage3() {
  const root = $("#stage3");
  if (!state.id || !state.manifest) { swap(root, head(3, "Render", ""), needProject()); return; }
  const ready = state.status.scenes.every(s => Object.values(s.frames).every(Boolean));
  const doRender = async execute => {
    // read the form before run() redraws the page: a redraw unticks "replace" and resets scene, resolution, steps and seed
    const form = { scene: sceneArg("#rScene"), replace: $("#rReplace").checked, resolution: $("#rRes").value,
      steps: Number($("#rSteps").value), seed: Number($("#rSeed").value) };
    if (execute && !await confirmAction("Render with MiniMax H3 on the GPU box?\nOne render per clip; finished clips are kept and skipped unless you ticked replace.", "Render")) return;
    return run(execute ? "Rendering clips" : "Planning render", execute ? "This is the slow step: minutes per clip." : "Building the command list…", async () => {
      const stop = execute ? await trackProgress("clips", "clips rendered", form.scene) : () => {};
      try {
      const out = await post(`/projects/${state.id}/render`, { execute, ...form });
      state.log = out.log;
      } finally { stop(); }
    });
  };
  swap(root, 
    head(3, "Render", "Two FL2VA renders per scene: start→middle, then middle→end. H3 only takes two boundary frames per render, so the middle frame is shared."),
    !ready && h("div", { class: "callout" }, "Some frames are missing. Rendering needs all three frames of each scene it renders."),
    !state.caps.gpu_render && h("div", { class: "callout" }, "No reachable MiniMax server: set MINIMAX_H3_FL2VA_URL in .env (the FL2VA sd-server, e.g. http://127.0.0.1:8002) and restart. Only the free preview works until then."),
    h("div", { class: "panel" },
      h("div", { class: "metric-row" }, h("div", {}, h("span", {}, "Scenes fully rendered"), h("strong", {}, `${state.status.clips_done} / ${state.status.scenes.length}`))),
      h("div", { class: "form-grid" },
        h("div", { class: "field" }, h("label", {}, "Scene"), sceneSelect("rScene")),
        h("div", { class: "field" }, h("label", {}, "Seconds per clip"), h("input", { type: "number", value: clipSeconds(state.manifest), disabled: true,
          title: "Set in step 1 (Seconds per clip). Clips already rendered keep their length until you replace them." })),
        h("div", { class: "field" }, h("label", {}, "Resolution"),
          h("select", { id: "rRes", onchange: e => { renderCfg().resolution = e.target.value; } }, ...["480P", "768P", "1080P"].map(r => h("option", { value: r, selected: r === renderCfg().resolution }, r)))),
        h("div", { class: "field" }, h("label", {}, "Sampling steps"), h("input", { id: "rSteps", type: "number", min: 1, max: 50, value: renderCfg().steps, onchange: e => { renderCfg().steps = Number(e.target.value); } })),
        h("div", { class: "field" }, h("label", {}, "Seed"), h("input", { id: "rSeed", type: "number", value: renderCfg().seed, onchange: e => { renderCfg().seed = Number(e.target.value); } })),
        h("div", { class: "field span-2" }, h("label", { class: "muted" }, h("input", { id: "rReplace", type: "checkbox", style: "width:auto;margin-right:8px" }),
          "Replace existing clips of the selected scenes (use this to re-render after changing a prompt; applies only when you render, not on preview)"))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview prints the exact GPU commands. Rendering spends GPU time, not credits."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working || !ready, onclick: () => doRender(false) }, "Preview commands"),
          h("button", { class: "button primary", disabled: state.working || !ready || !state.caps.gpu_render, onclick: () => doRender(true) }, "Render on GPU"))), logBox()),
    ...state.manifest.scenes.map((sc, i) => h("div", { class: "panel" }, h("h3", {}, sc.id),
      h("div", { class: "actions" }, sceneRenderButton(sc, state.status.scenes[i])),
      h("div", { class: "clips2" }, ...Object.keys(state.status.scenes[i].clips).map(p => state.status.scenes[i].clips[p]
        ? h("video", { controls: true, preload: "none", src: media(`clips/${sc.id}_${p}.webm`) })
        : h("div", { class: "missing frames3", style: "display:block" }, h("div", { class: "missing" }, `Clip ${p.toUpperCase()} not rendered`)))))));
}

// ------------------------------------------------------------------ step 4: assemble
function stage4() {
  const root = $("#stage4");
  if (!state.id || !state.manifest) { swap(root, head(4, "Assemble", ""), needProject()); return; }
  const doAssemble = async execute => {
    // a number field shows "0,15" in a decimal-comma browser and may hand over "" or "0,15": read it ourselves, so a
    // volume is never lost (the server would fall back to its default for "") and a bad one is said out loud
    const volume = (sel, label) => {
      const text = $(sel).value.trim().replace(",", "."), n = Number(text);
      if (!text || !Number.isFinite(n) || n < 0 || n > 1) { notice(`${label} must be a number from 0 to 1 (you have "${$(sel).value}").`, true); return null; }
      return n;
    };
    const music = volume("#aVol", "Music volume"), sfx = volume("#aSfxVol", "Sound effects volume");
    if (music === null || sfx === null) return;
    const fd = new FormData();
    fd.append("execute", execute); fd.append("replace", $("#aReplace").checked);
    fd.append("music_volume", music); fd.append("sfx_volume", sfx); fd.append("subtitles", $("#aSubs").value); fd.append("output_resolution", $("#aOut").value);
    if ($("#aVoice").files[0]) fd.append("voice", $("#aVoice").files[0]);
    if ($("#aMusic").files[0]) fd.append("music", $("#aMusic").files[0]);
    return run(execute ? "Assembling" : "Planning assembly", "Trimming and joining clips with ffmpeg…", async () => {
      const out = await api(`/projects/${state.id}/assemble`, { method: "POST", body: fd });
      state.log = out.log;
    });
  };
  const s = state.status;
  const doVoice = async execute => {
    if (execute && !await confirmAction(`Convert ${s.voices_total - s.voices_done} speaking clip(s) into their characters' voices with ElevenLabs?\nThis spends credits. Clips that already have a voice are kept.`, "Convert")) return;
    return run(execute ? "Converting voices" : "Planning voices", "H3's audio is converted clip by clip…", async () => {
      const out = await post(`/projects/${state.id}/voice`, { execute });
      state.log = out.log;
    });
  };
  const doNarrate = async execute => {
    const redo = execute && $("#aRedoNarr")?.checked;
    if (execute && !await confirmAction(redo
      ? `Voice all ${s.narration_total} narrated line(s) again with ElevenLabs?\nThis spends credits and replaces the current narration. Frames and clips are not touched; run Assemble afterwards.`
      : `Narrate ${s.narration_total - s.narration_done} line(s) with ElevenLabs?\nThis spends credits. Lines that already have narration are kept.`, "Narrate")) return;
    return run(execute ? "Generating narration" : "Planning narration", "One take per narrated half-scene…", async () => {
      const out = await post(`/projects/${state.id}/narrate`, { execute, replace: redo });
      state.log = out.log;
    });
  };
  const doSfx = async execute => {
    // read the form before run() redraws the page
    const redo = execute && $("#aRedoSfx")?.checked, provider = $("#aSfxProvider")?.value || "stable_audio", paid = provider === "elevenlabs";
    if (execute && (paid ? !state.caps.voice_api_key : !state.caps.sfx_model)) {
      notice(paid ? "No ElevenLabs key on this machine (HEYHI_ELEVENLABS_API_KEY)." : "Stable Audio Open is not installed on this machine.", true);
      return;
    }
    const unwatched = s.sfx_total - s.sfx_watched;
    const makers = paid ? "ElevenLabs makes each sound (paid, one call per sound)" : "the sounds are made on this machine's GPU (free)";
    if (execute && !await confirmAction(redo
      ? `Watch all ${s.sfx_total} clip(s) again and make their sound effects again?\nThe OpenAI vision model looks at every clip (a few cents each); ${makers}. The current effects are replaced; run Assemble afterwards.`
      : `Decide and make sound effects for ${s.sfx_total} clip(s)?\n${unwatched} not watched yet: the OpenAI vision model looks at each (a few cents each), then ${makers}. Clips already watched keep their decision.`, "Make effects")) return;
    return run(execute ? "Watching the clips and making sound effects" : "Planning sound effects", "One look per clip, then the sounds…", async () => {
      const out = await post(`/projects/${state.id}/sfx`, { execute, replace: redo, provider });
      state.log = out.log;
    });
  };
  const planText = p => p === null ? "not watched yet" : !p.ambience && !p.effects.length ? "silent"
    : [p.ambience ? `ambience "${p.ambience}"` : "", ...p.effects.map(e => `"${e.sound}" at ${e.at.toFixed(2)} s`)].filter(Boolean).join("; ");
  const planRows = (s.scenes || []).flatMap((sc, i) => Object.entries(sc.sfx || {}).map(([half, p]) =>
    h("li", {}, `Shot ${i + 1}, half ${half.toUpperCase()}: ${planText(p)}` + (p && p.dropped.length ? ` (left out: ${p.dropped.join("; ")})` : ""))));
  const sfxPanel = s.sfx_total > 0 && h("div", { class: "panel" }, h("h3", {}, "Sound effects"),
    h("p", { class: "muted" }, "Decided from the finished clips, not from the script: software measures when things move in each rendered clip, then a vision model looks at each movement and says what it is and what it would sound like (or that it makes no sound, like the presenter talking), plus an ambience for the place. Each sound starts exactly when its movement does. Only what it is confident about is kept, so a clip with nothing clear stays silent. The sounds are made with Stable Audio Open on this machine's GPU (free) or with ElevenLabs (paid), laid under the speech and pushed down while anyone speaks. H3's own sound is never used."),
    h("div", { class: "metric-row" }, h("div", {}, h("span", {}, "Clips watched"), h("strong", {}, `${s.sfx_watched} / ${s.sfx_total}`)),
      h("div", {}, h("span", {}, "Sounds placed"), h("strong", {}, String(s.sfx_sounds)))),
    planRows.length > 0 && h("ul", { class: "muted" }, ...planRows),
    h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview is free and watches nothing. Generating calls the OpenAI vision model once per clip, then runs the GPU a few seconds per sound."),
      h("div", { class: "actions" },
        h("button", { class: "button secondary", disabled: state.working, onclick: () => doSfx(false) }, "Preview plan"),
        h("label", { class: "muted", style: "display:flex;align-items:center;gap:6px" },
          h("input", { type: "checkbox", id: "aRedoSfx", style: "width:auto" }), "Watch and make every effect again"),
        h("select", { id: "aSfxProvider", title: "Who makes the sounds", onchange: e => { state.sfxProvider = e.target.value; } },
          h("option", { value: "stable_audio", selected: state.sfxProvider !== "elevenlabs" }, "Stable Audio Open (this GPU, free)"),
          h("option", { value: "elevenlabs", selected: state.sfxProvider === "elevenlabs" }, "ElevenLabs (paid)")),
        h("button", { class: "button primary", disabled: state.working || !state.caps.ffmpeg || !state.caps.image_api_key,
          title: !state.caps.image_api_key ? "No OpenAI API key on this machine: needed to watch the clips" : "", onclick: () => doSfx(true) }, "Generate sound effects"))));
  const narrationPanel = s.narration_total > 0 && h("div", { class: "panel" }, h("h3", {}, "Narration"),
    h("p", { class: "muted" }, "The narrator reads line A and line B of every shot where no character speaks on screen, in the narrator voice chosen in step 1: lively and at a natural pace. Each line starts half a second into its clip and is sped up slightly only if it runs long."),
    h("div", { class: "metric-row" }, h("div", {}, h("span", {}, "Narrated lines generated"), h("strong", {}, `${s.narration_done} / ${s.narration_total}`))),
    h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview is free. Generating calls ElevenLabs once per line."),
      h("div", { class: "actions" },
        h("button", { class: "button secondary", disabled: state.working, onclick: () => doNarrate(false) }, "Preview plan"),
        h("label", { class: "muted", style: "display:flex;align-items:center;gap:6px" },
          h("input", { type: "checkbox", id: "aRedoNarr", style: "width:auto" }), "Voice every line again"),
        h("button", { class: "button primary", disabled: state.working || !state.caps.voice_api_key || !state.caps.ffmpeg,
          title: state.caps.voice_api_key ? "" : "no ElevenLabs key on this machine", onclick: () => doNarrate(true) }, "Generate narration (paid)"))));
  const voicePanel4 = s.voices_total > 0 && h("div", { class: "panel" }, h("h3", {}, "Character voices"),
    h("p", { class: "muted" }, "H3 speaks each line and lip-syncs it in its own voice. This step converts that audio into the character's chosen voice (same timing, so the lips still match) before assembly. Choose the voices in step 1."),
    h("div", { class: "metric-row" }, h("div", {}, h("span", {}, "Speaking clips with their voice"), h("strong", {}, `${s.voices_done} / ${s.voices_total}`))),
    h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview is free. Converting calls ElevenLabs once per speaking clip."),
      h("div", { class: "actions" },
        h("button", { class: "button secondary", disabled: state.working, onclick: () => doVoice(false) }, "Preview plan"),
        h("button", { class: "button primary", disabled: state.working || s.voices_done === s.voices_total || s.clips_done === 0 || !state.caps.voice_api_key || !state.caps.ffmpeg,
          title: state.caps.voice_api_key ? "" : "no ElevenLabs key on this machine", onclick: () => doVoice(true) }, "Convert voices (paid)"))), logBox());
  swap(root, 
    head(4, "Assemble", "Trims every clip, joins them with simple cuts, drops H3's own audio and lays the character voices, your narration, the sound effects and music over it. No subtitles or transitions yet."),
    narrationPanel,
    sfxPanel,
    voicePanel4,
    s.clips_done < s.scenes.length && h("div", { class: "callout" }, "Not every scene has both clips yet; assembly needs all of them."),
    h("div", { class: "panel" }, h("div", { class: "form-grid" },
      h("div", { class: "field" }, h("label", {}, `Narration (.mp3 .wav .m4a)${s.has_voice ? " — one is saved; choose a file to replace it" : ""}`), h("input", { id: "aVoice", type: "file", accept: ".mp3,.wav,.m4a,audio/*" })),
      h("div", { class: "field" }, h("label", {}, `Music, needs narration or voiced speaking clips${s.has_music ? " — one is saved" : ""}`), h("input", { id: "aMusic", type: "file", accept: ".mp3,.wav,.m4a,audio/*" })),
      h("div", { class: "field" }, h("label", {}, "Music volume (0–1)"), h("input", { id: "aVol", type: "number", min: 0, max: 1, step: 0.05, value: 0.1 })),
      h("div", { class: "field" }, h("label", {}, `Sound effects volume (0–1)${s.sfx_sounds ? "" : " — no effects yet"}`), h("input", { id: "aSfxVol", type: "number", min: 0, max: 1, step: 0.05, value: 0.2 })),
      h("div", { class: "field" }, h("label", {}, "Subtitles (each spoken line, timed to its audio)"),
        h("select", { id: "aSubs" }, h("option", { value: "boxed" }, "Rounded box (same as the studio)"), h("option", { value: "ass" }, "Rounded box, one ASS file (needs libass)"), h("option", { value: "none" }, "None"))),
      h("div", { class: "field" }, h("label", {}, "Final video size"),
        h("select", { id: "aOut" }, h("option", { value: "720P" }, "720p · 1280×720"), h("option", { value: "1080P" }, "1080p · 1920×1080"))),
      h("div", { class: "field" }, h("label", {}, "Existing final video"),
        h("label", { class: "muted" }, h("input", { id: "aReplace", type: "checkbox", style: "width:auto;margin-right:8px" }), "Replace it (the script refuses to overwrite)"))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Free, local ffmpeg."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working, onclick: () => doAssemble(false) }, "Preview command"),
          h("button", { class: "button primary", disabled: state.working || s.clips_done < s.scenes.length || !state.caps.ffmpeg, onclick: () => doAssemble(true) }, "Assemble video"))), logBox()),
    s.final && h("div", { class: "panel" }, h("h3", {}, "Final video"),
      h("video", { class: "player", controls: true, preload: "none", src: media("final/video.mp4") }),
      h("p", {}, h("a", { href: media("final/video.mp4"), download: "frame_slice.mp4" }, "Download"))));
}

// ------------------------------------------------------------------ step 5: gaps
function stage5() {
  swap($("#stage5"), 
    head(5, "Not built yet", "What this page shows versus what the Atlas pipeline will need. Everything above is real backend behavior; these are the missing links."),
    h("div", { class: "panel" }, h("ul", { class: "gap-list" },
      h("li", {}, h("b", {}, "Storyboard authoring: "), "scene descriptions, motions and style are typed by hand. A Director step (Gemini) should produce this JSON from the source text and config."),
      h("li", {}, h("b", {}, "User config: "), "no language, audience, depth, objective or source upload; the script has no notion of them."),
      h("li", {}, h("b", {}, "Characters and voices: "), "characters are generated from text (no library or photo upload yet). Speaking characters get an ElevenLabs voice here; the narrator's voice and music are still files you bring."),
      h("li", {}, h("b", {}, "Frame fixes: "), "a bad frame can be replaced by uploading your own image, but there is no “regenerate this one frame” button and no style-reference upload."),
      h("li", {}, h("b", {}, "GPU render: "), "renders go to the FL2VA sd-server through the Atlas H3 client (the old local sd-cli path remains in the script as a fallback). Not yet shared with the Studio scene pipeline."),
      h("li", {}, h("b", {}, "Long jobs: "), "requests block until a stage ends, with no per-frame or per-clip progress; refresh shows results but not “still running” beyond the busy lock."),
      h("li", {}, h("b", {}, "Cost tracking: "), "image calls are not written to the Atlas cost log."),
      h("li", {}, h("b", {}, "Narrator voice-over, subtitles, music, transitions: "), "the narrator's lines are written but not voiced here (no TTS, Lyria or Atlas renderer layers); assembly is plain cuts. A narration file you upload plays over the whole video, including speaking clips, so it should be silent there."),
      h("li", {}, h("b", {}, "Fixed timing: "), "every clip has the project's one length (5 s by default, 4 to 10 s in step 1) regardless of the narration; lines are written to fit it."))));
}

// ------------------------------------------------------------------ boot
(async function boot() {
  renderAll();
  try { state.defaults = await api("/defaults"); state.caps = state.defaults.capabilities; }
  catch (e) { notice(`Could not load defaults: ${e.message}`, true); }
  let last = null;
  try { last = localStorage.getItem("atlas_frame_slice"); } catch { /* blocked */ }
  if (last) setProject(last); else renderAll();
})();
