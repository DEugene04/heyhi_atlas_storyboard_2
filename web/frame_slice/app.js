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

const state = { id: null, manifest: null, status: null, caps: null, defaults: null,
  draft: null, step: 1, working: false, bust: Date.now(), log: "" };

// ------------------------------------------------------------------ helpers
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
const media = rel => `/frame-slice/files/${state.id}/${rel}?t=${state.bust}`;

// ------------------------------------------------------------------ state
async function refresh() {
  if (state.id) {
    try {
      const p = await api(`/projects/${state.id}`);
      state.manifest = p.manifest; state.status = p.status; state.caps = p.capabilities;
    } catch (e) { notice(e.message, true); setProject(null); return; }
  }
  renderAll();
}
function setProject(id) {
  state.id = id; state.manifest = state.status = null; state.log = ""; state.bust = Date.now();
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
    ["Image API key", c.image_api_key], ["MiniMax FL2VA server", c.gpu_render], ["ffmpeg", c.ffmpeg],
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
  if (!d) { root.replaceChildren(h("div", { class: "empty-state" }, "Loading…")); return; }
  const picker = h("select", { id: "projPicker" }, h("option", { value: "" }, "Choose a project…"));
  api("/projects").then(rows => {
    picker.replaceChildren(h("option", { value: "" }, rows.length ? "Choose a project…" : "No saved projects"),
      ...rows.map(r => h("option", { value: r.project_id, selected: r.project_id === state.id }, `${r.project_id} · ${r.scenes} scene(s)`)));
  }).catch(() => {});
  root.replaceChildren(
    head(1, "Storyboard", "Everything here is hand-written: the global style and, per scene, the three frame descriptions and two motions. Nothing generates it yet — that is the future Director layer."),
    h("div", { class: "panel" }, h("div", { class: "field" }, h("label", {}, "Open a saved project"),
      h("div", { class: "input-action" }, picker,
        h("button", { class: "button secondary", onclick: () => picker.value && setProject(picker.value) }, "Open")))),
    h("div", { class: "panel" }, h("h3", {}, "New storyboard"),
      h("div", { class: "field" }, h("label", {}, "Style (applied to every frame and clip)"),
        h("textarea", { rows: 3, oninput: e => { d.style = e.target.value; } }, d.style)),
      h("div", { class: "actions", style: "margin-top:12px" },
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.example)); renderAll(); } }, "Load example"),
        h("button", { class: "button", onclick: () => { state.draft = JSON.parse(JSON.stringify(state.defaults.sheet_example)); renderAll(); } }, "Load example with style sheet"))),
    sheetEditor(d),
    ...d.scenes.map((sc, i) => h("div", { class: "scene-edit" },
      h("header", {}, h("h4", {}, `Scene ${i + 1}`),
        h("button", { class: "button small danger", disabled: d.scenes.length < 2, onclick: () => { d.scenes.splice(i, 1); renderAll(); } }, "Remove")),
      h("div", { class: "form-grid" },
        h("div", { class: "field" }, h("label", {}, "Scene id (letters, digits, _ -)"),
          h("input", { value: sc.id, oninput: e => { sc.id = e.target.value.trim(); } })),
        ...FIELDS.map(([k, label, rows]) => h("div", { class: `field${rows > 1 ? " span-2" : ""}` }, h("label", {}, label),
          rows > 1 ? h("textarea", { rows, oninput: e => { sc[k] = e.target.value; } }, sc[k] || "")
            : h("input", { value: sc[k] || "", oninput: e => { sc[k] = e.target.value; } })))))),
    h("div", { class: "approval-bar" },
      h("button", { class: "button", onclick: () => { d.scenes.push({ id: `scene${String(d.scenes.length + 1).padStart(2, "0")}`, title: "", start: "", middle: "", end: "", motion_a: "", motion_b: "" }); renderAll(); } }, "+ Add scene"),
      h("span", { class: "muted" }, "Free: saves and validates the storyboard."),
      h("button", { class: "button primary", disabled: state.working, onclick: saveProject }, "Save storyboard →")));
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
    const out = await post("/projects", state.draft);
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
  if (!state.id || !state.manifest) { root.replaceChildren(head(2, "Frames", ""), needProject()); return; }
  const missing = state.status.scenes.reduce((n, s) => n + Object.values(s.frames).filter(v => !v).length, 0);
  const doFrames = async execute => {
    if (execute && !await confirmAction(`Generate ${missing} missing frame(s) with the OpenAI image API?\nThis spends credits. Existing frames are kept.`, "Generate")) return;
    return run(execute ? "Generating frames" : "Planning frames", "Each frame is one image call; start → middle → end run in order…", async () => {
      const out = await post(`/projects/${state.id}/frames`, { execute, scene: sceneArg("#fsScene"), image_quality: $("#fsQuality").value, workers: Number($("#fsWorkers").value) });
      state.log = out.log; state.bust = Date.now();
    });
  };
  const sh = state.status.sheet;
  const sheetGate = sh.configured && !sh.exists;
  const anyFrame = state.status.scenes.some(sc => Object.values(sc.frames).some(Boolean));
  const doSheet = async (execute, replace = false) => {
    if (execute && !await confirmAction(replace ? "Replace the style sheet with a new one?\nThis is one paid image call." : "Generate the style sheet with the OpenAI image API?\nThis is one paid image call.", "Generate")) return;
    return run(execute ? "Generating style sheet" : "Planning style sheet", "One image call…", async () => {
      const out = await post(`/projects/${state.id}/sheet`, { execute, replace, image_quality: $("#shQuality").value });
      state.log = out.log; state.bust = Date.now();
    });
  };
  const sheetPanel = !sh.configured ? null : h("div", { class: "panel" }, h("h3", {}, "Style sheet"),
    h("p", { class: "muted" }, "One reference page with the palette, characters and props. Review it: every scene's start frame is generated from it, so fix the sheet before generating frames."),
    sh.exists ? h("a", { href: media("images/style_sheet.png"), target: "_blank" }, h("img", { src: media("images/style_sheet.png"), alt: "style sheet", style: "width:100%;border-radius:12px;border:1px solid var(--line)" }))
      : h("div", { class: "empty-state" }, "Not generated yet"),
    h("div", { class: "approval-bar" },
      h("div", { class: "field", style: "max-width:160px" }, h("label", {}, "Quality"),
        h("select", { id: "shQuality" }, ...["high", "medium", "low"].map(q => h("option", { value: q }, q)))),
      h("div", { class: "actions" },
        h("button", { class: "button secondary", disabled: state.working, onclick: () => doSheet(false) }, "Preview plan"),
        !sh.exists && h("button", { class: "button primary", disabled: state.working || !state.caps.image_api_key, onclick: () => doSheet(true) }, "Generate sheet (paid)"),
        sh.exists && h("button", { class: "button danger", disabled: state.working || anyFrame || !state.caps.image_api_key,
          title: anyFrame ? "Frames already exist from this sheet" : "", onclick: () => doSheet(true, true) }, "Replace sheet (paid)"))));
  root.replaceChildren(
    head(2, "Frames", "Start → middle → end per scene. The middle is an edit of the start; the end is an edit of the middle. With a style sheet, every start frame is generated from it, and scenes run in parallel. Review every frame before spending GPU time."),
    sheetPanel,
    h("div", { class: "panel" }, h("div", { class: "metric-row" },
      h("div", {}, h("span", {}, "Scenes with all 3 frames"), h("strong", {}, `${state.status.frames_done} / ${state.status.scenes.length}`)),
      h("div", {}, h("span", {}, "Frames still missing"), h("strong", {}, missing))),
      h("div", { class: "form-grid" },
        h("div", { class: "field" }, h("label", {}, "Scene"), sceneSelect("fsScene")),
        h("div", { class: "field" }, h("label", {}, "Image quality"),
          h("select", { id: "fsQuality" }, ...["medium", "low", "high"].map(q => h("option", { value: q }, q)))),
        h("div", { class: "field" }, h("label", {}, "Scenes at the same time (1–8)"),
          h("input", { id: "fsWorkers", type: "number", min: 1, max: 8, value: 4 }))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview is free. Generating calls gpt-image-2 once per missing frame."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working, onclick: () => doFrames(false) }, "Preview plan"),
          h("button", { class: "button primary", disabled: state.working || !missing || !state.caps.image_api_key || sheetGate, onclick: () => doFrames(true) },
            !state.caps.image_api_key ? "No image API key" : sheetGate ? "Generate the style sheet first" : "Generate missing frames (paid)"))), logBox()),
    ...state.manifest.scenes.map((sc, i) => h("div", { class: "panel" },
      h("h3", {}, `${sc.id} — ${sc.title || ""}`),
      h("div", { class: "frames3" }, ...["start", "middle", "end"].map(p => h("figure", {},
        state.status.scenes[i].frames[p] ? h("a", { href: media(`images/${sc.id}_${p}.png`), target: "_blank" }, h("img", { src: media(`images/${sc.id}_${p}.png`), alt: `${sc.id} ${p}` }))
          : h("div", { class: "missing" }, "Not generated"), h("figcaption", {}, p[0].toUpperCase() + p.slice(1))))),
      h("p", { class: "motion" }, h("b", {}, "First motion: "), sc.motion_a),
      h("p", { class: "motion" }, h("b", {}, "Second motion: "), sc.motion_b))));
}

// ------------------------------------------------------------------ step 3: render
function stage3() {
  const root = $("#stage3");
  if (!state.id || !state.manifest) { root.replaceChildren(head(3, "Render", ""), needProject()); return; }
  const ready = state.status.scenes.every(s => Object.values(s.frames).every(Boolean));
  const doRender = async execute => {
    if (execute && !await confirmAction("Render with MiniMax H3 on the GPU box?\nTwo renders per scene; finished clips are kept and skipped.", "Render")) return;
    return run(execute ? "Rendering clips" : "Planning render", execute ? "This is the slow step: minutes per clip." : "Building the command list…", async () => {
      const out = await post(`/projects/${state.id}/render`, { execute, scene: sceneArg("#rScene"),
        seconds: Number($("#rSeconds").value), steps: $("#rSteps").value ? Number($("#rSteps").value) : null, seed: Number($("#rSeed").value) });
      state.log = out.log; state.bust = Date.now();
    });
  };
  root.replaceChildren(
    head(3, "Render", "Two FL2VA renders per scene: start→middle, then middle→end. H3 only takes two boundary frames per render, so the middle frame is shared."),
    !ready && h("div", { class: "callout" }, "Some frames are missing. Rendering needs all three frames of each scene it renders."),
    !state.caps.gpu_render && h("div", { class: "callout" }, "No reachable MiniMax server: set MINIMAX_H3_FL2VA_URL in .env (the FL2VA sd-server, e.g. http://127.0.0.1:8002) and restart. Only the free preview works until then."),
    h("div", { class: "panel" },
      h("div", { class: "metric-row" }, h("div", {}, h("span", {}, "Scenes fully rendered"), h("strong", {}, `${state.status.clips_done} / ${state.status.scenes.length}`))),
      h("div", { class: "form-grid" },
        h("div", { class: "field" }, h("label", {}, "Scene"), sceneSelect("rScene")),
        h("div", { class: "field" }, h("label", {}, "Seconds per half-scene (4–15)"), h("input", { id: "rSeconds", type: "number", min: 4, max: 15, step: 0.5, value: 5 })),
        h("div", { class: "field" }, h("label", {}, "Steps (blank = server default)"), h("input", { id: "rSteps", type: "number", min: 1, max: 50, placeholder: "server default" })),
        h("div", { class: "field" }, h("label", {}, "Seed"), h("input", { id: "rSeed", type: "number", value: 900 }))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Preview prints the exact GPU commands. Rendering spends GPU time, not credits."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working || !ready, onclick: () => doRender(false) }, "Preview commands"),
          h("button", { class: "button primary", disabled: state.working || !ready || !state.caps.gpu_render, onclick: () => doRender(true) }, "Render on GPU"))), logBox()),
    ...state.manifest.scenes.map((sc, i) => h("div", { class: "panel" }, h("h3", {}, sc.id),
      h("div", { class: "clips2" }, ...["a", "b"].map(p => state.status.scenes[i].clips[p]
        ? h("video", { controls: true, preload: "metadata", src: media(`clips/${sc.id}_${p}.webm`) })
        : h("div", { class: "missing frames3", style: "display:block" }, h("div", { class: "missing" }, `Clip ${p.toUpperCase()} not rendered`)))))));
}

// ------------------------------------------------------------------ step 4: assemble
function stage4() {
  const root = $("#stage4");
  if (!state.id || !state.manifest) { root.replaceChildren(head(4, "Assemble", ""), needProject()); return; }
  const doAssemble = async execute => {
    const fd = new FormData();
    fd.append("execute", execute); fd.append("replace", $("#aReplace").checked);
    fd.append("seconds", $("#aSeconds").value); fd.append("clip_seconds", $("#aClip").value);
    fd.append("music_volume", $("#aVol").value);
    if ($("#aVoice").files[0]) fd.append("voice", $("#aVoice").files[0]);
    if ($("#aMusic").files[0]) fd.append("music", $("#aMusic").files[0]);
    return run(execute ? "Assembling" : "Planning assembly", "Trimming and joining clips with ffmpeg…", async () => {
      const out = await api(`/projects/${state.id}/assemble`, { method: "POST", body: fd });
      state.log = out.log; state.bust = Date.now();
    });
  };
  const s = state.status;
  root.replaceChildren(
    head(4, "Assemble", "Trims every clip, joins them with simple cuts, drops H3's own audio and lays your narration and music over it. No subtitles or transitions yet."),
    s.clips_done < s.scenes.length && h("div", { class: "callout" }, "Not every scene has both clips yet; assembly needs all of them."),
    h("div", { class: "panel" }, h("div", { class: "form-grid" },
      h("div", { class: "field" }, h("label", {}, `Narration (.mp3 .wav .m4a)${s.has_voice ? " — one is saved; choose a file to replace it" : ""}`), h("input", { id: "aVoice", type: "file", accept: ".mp3,.wav,.m4a,audio/*" })),
      h("div", { class: "field" }, h("label", {}, `Music, needs narration${s.has_music ? " — one is saved" : ""}`), h("input", { id: "aMusic", type: "file", accept: ".mp3,.wav,.m4a,audio/*" })),
      h("div", { class: "field" }, h("label", {}, "Seconds each clip was rendered at"), h("input", { id: "aSeconds", type: "number", step: 0.5, value: 5 })),
      h("div", { class: "field" }, h("label", {}, "Trim each clip to (seconds)"), h("input", { id: "aClip", type: "number", step: 0.5, value: 5 })),
      h("div", { class: "field" }, h("label", {}, "Music volume (0–1)"), h("input", { id: "aVol", type: "number", min: 0, max: 1, step: 0.05, value: 0.1 })),
      h("div", { class: "field" }, h("label", {}, "Existing final video"),
        h("label", { class: "muted" }, h("input", { id: "aReplace", type: "checkbox", style: "width:auto;margin-right:8px" }), "Replace it (the script refuses to overwrite)"))),
      h("div", { class: "approval-bar" }, h("span", { class: "cost-hint" }, "Free, local ffmpeg."),
        h("div", { class: "actions" },
          h("button", { class: "button secondary", disabled: state.working, onclick: () => doAssemble(false) }, "Preview command"),
          h("button", { class: "button primary", disabled: state.working || s.clips_done < s.scenes.length || !state.caps.ffmpeg, onclick: () => doAssemble(true) }, "Assemble video"))), logBox()),
    s.final && h("div", { class: "panel" }, h("h3", {}, "Final video"),
      h("video", { class: "player", controls: true, src: media("final/video.mp4") }),
      h("p", {}, h("a", { href: media("final/video.mp4"), download: "frame_slice.mp4" }, "Download"))));
}

// ------------------------------------------------------------------ step 5: gaps
function stage5() {
  $("#stage5").replaceChildren(
    head(5, "Not built yet", "What this page shows versus what the Atlas pipeline will need. Everything above is real backend behavior; these are the missing links."),
    h("div", { class: "panel" }, h("ul", { class: "gap-list" },
      h("li", {}, h("b", {}, "Storyboard authoring: "), "scene descriptions, motions and style are typed by hand. A Director step (Gemini) should produce this JSON from the source text and config."),
      h("li", {}, h("b", {}, "User config: "), "no language, audience, depth, objective or source upload; the script has no notion of them."),
      h("li", {}, h("b", {}, "Characters and voices: "), "no character library or voice selection; narration and music are files you bring."),
      h("li", {}, h("b", {}, "Frame fixes: "), "a bad frame has to be replaced or deleted by hand on disk (the script keeps existing PNGs). No regenerate button, no style-reference upload."),
      h("li", {}, h("b", {}, "GPU render: "), "renders go to the FL2VA sd-server through the Atlas H3 client (the old local sd-cli path remains in the script as a fallback). Not yet shared with the Studio scene pipeline."),
      h("li", {}, h("b", {}, "Long jobs: "), "requests block until a stage ends, with no per-frame or per-clip progress; refresh shows results but not “still running” beyond the busy lock."),
      h("li", {}, h("b", {}, "Cost tracking: "), "image calls are not written to the Atlas cost log."),
      h("li", {}, h("b", {}, "Narration, subtitles, music, transitions: "), "not generated here (no TTS, Lyria or Atlas renderer layers); assembly is plain cuts."),
      h("li", {}, h("b", {}, "Fixed timing: "), "every half-scene is a flat 5 s regardless of the narration."))));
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
