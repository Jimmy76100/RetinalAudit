"use strict";
const $ = id => document.getElementById(id);
const grades = ["No DR","Mild","Moderate","Severe","Proliferative"];
const gradeLong = [
  "Grade 0 · No DR",
  "Grade 1 · Mild NPDR",
  "Grade 2 · Moderate NPDR",
  "Grade 3 · Severe NPDR",
  "Grade 4 · Proliferative DR"
];
const MODEL_LABELS = {
  "best_convnext_coral_512.pth": ["ConvNeXt-Tiny (512 px)", "General CORAL reader"],
  "best_coral_512_augmented.pth": ["DenseNet-121 Augmented (512 px)", "Primary CORAL + Grad-CAM reader"],
  "best_densenet384_augmented.pth": ["DenseNet-121 Multi-Res (384 px)", "Wider-context reader"],
  "best_supcon_coral_512.pth": ["DenseNet-121 Contrastive (512 px)", "SupCon feature reader"],
  "best_specialist_234_512.pth": ["EfficientNetV2-S Specialist", "Upper-stage specialist (Grades 2–4)"],
  "best_pure_aptos_spec_convnext.pth": ["ConvNeXt-Tiny Specialist", "Pure-APTOS specialist (Grades 2–4)"],
  "best_pure_aptos_spec_densenet.pth": ["DenseNet-121 Specialist", "Pure-APTOS specialist (Grades 2–4)"],
  "idrid_ft_densenet512.pth": ["DenseNet-121 Hospital Transfer", "IDRiD Kowa-tuned reader"],
  "idrid_ft_convnext512.pth": ["ConvNeXt-Tiny Hospital Transfer", "IDRiD Kowa-tuned reader"]
};
const BIO_FRIENDLY = {
  "BIO-1": "Overall eye brightness",
  "BIO-2": "Light-to-dark contrast",
  "BIO-3": "Bright vs. dark spot balance",
  "BIO-4": "Bright yellow spot level",
  "BIO-5": "Peak bright highlights",
  "BIO-6": "Red-to-green color balance",
  "BIO-7": "Dark spot fraction",
  "BIO-8": "Blood vessel sharpness"
};
const GATE_QUESTIONS = [
  ["1. Any DR signs? (Grade 1+)", "P(y > 0)"],
  ["2. Moderate or worse? (Grade 2+)", "P(y > 1)"],
  ["3. Severe or worse? (Grade 3+)", "P(y > 2)"],
  ["4. Proliferative DR? (Grade 4)", "P(y > 3)"]
];
const PANEL_CAPTIONS = [
  ["Original Eye Photo", "Raw retinal photograph cropped to remove dark borders."],
  ["Enhanced Contrast View (Ben Graham)", "Lighting balanced so tiny bleeds and yellow fluid spots stand out."],
  ["AI Focus Map (Live Grad-CAM)", "Red and yellow glowing zones show where the AI focused most."]
];
const pct = value => (100 * value).toFixed(1) + "%";
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
let scan = null, picked = null, sample = "", busy = false, explanation = "";
function lock(value) {
  busy = value;
  $("scanFields").disabled = value;
  ["pdf","explain","llm","question"].forEach(id => $(id).disabled = value);
  $("qa").querySelector("button").disabled = value;
}
document.querySelectorAll(".tab").forEach(tab => tab.addEventListener("click", () => {
  document.querySelectorAll(".tabpage").forEach(section => section.hidden = section.id !== tab.dataset.tab);
  document.querySelectorAll(".tab").forEach(button => {
    button.classList.toggle("active",button === tab);
    if (button === tab) button.setAttribute("aria-current","page");
    else button.removeAttribute("aria-current");
  });
}));
function choose(file, demo = "") {
  if (busy) return;
  picked = file; sample = demo;
  $("fileName").textContent = file?.name || demo || "Drop a retinal eye photo here";
  $("error").textContent = "";
  $("results").hidden = true;
  scan = null;
}
$("file").addEventListener("change", event => choose(event.target.files[0]));
for (const type of ["dragover","dragleave","drop"]) $("drop").addEventListener(type, event => {
  event.preventDefault();
  $("drop").classList.toggle("over",type === "dragover");
  if (type === "drop" && !busy) choose(event.dataTransfer.files[0]);
});
document.querySelectorAll(".sample").forEach(button => button.addEventListener("click", () => {
  choose(null,button.dataset.sample); $("scanForm").requestSubmit();
}));
async function responseOrError(response) {
  if (response.ok) return response;
  const payload = await response.json().catch(() => ({}));
  throw new Error(payload.error || "The local server could not complete this request.");
}
async function post(path, body) {
  return responseOrError(await fetch("/api/" + path, {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  }));
}
$("scanForm").addEventListener("submit",async event => {
  event.preventDefault();
  if (busy) return;
  if (!picked && !sample) { $("error").textContent = "Choose an eye photo or click a demo image first."; return; }
  const data = new FormData();
  if (sample) data.set("sample",sample); else data.set("image",picked);
  data.set("mode",$("mode").value); data.set("views",$("views").value);
  lock(true); scan = null; explanation = "";
  $("error").textContent = ""; $("results").hidden = true; $("progress").hidden = false;
  $("step").textContent = "Preparing retinal image and eye measurements…"; $("meter").removeAttribute("value");
  try {
    const response = await responseOrError(await fetch("/api/predict",{method:"POST",body:data}));
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let partial = "";
    function consume(line) {
      if (!line.trim()) return;
      const message = JSON.parse(line);
      if (message.error) throw new Error(message.error);
      if (message.stage) {
        $("step").textContent = message.stage; $("meter").max = message.total; $("meter").value = message.step;
      }
      if (message.result) scan = message.result;
    }
    while (true) {
      const {value, done} = await reader.read();
      partial += decoder.decode(value,{stream:!done});
      const lines = partial.split("\n"); partial = lines.pop(); lines.forEach(consume);
      if (done) { consume(partial); break; }
    }
    if (!scan) throw new Error("The scan ended before a result arrived. Check the terminal and retry.");
    render(scan);
  } catch (error) { $("error").textContent = error.message; }
  finally { lock(false); $("progress").hidden = true; }
});

function buildRichTable(headers, rows, summaryRow) {
  const wrap = el("div", undefined, "scroll"), t = el("table"), head = t.createTHead().insertRow();
  headers.forEach(([title, sub]) => {
    const th = el("th");
    th.append(document.createTextNode(title));
    if (sub) th.append(el("small", sub));
    head.append(th);
  });
  const body = t.createTBody();
  rows.forEach(cells => {
    const tr = body.insertRow();
    cells.forEach(cell => {
      const td = tr.insertCell();
      if (Array.isArray(cell)) {
        td.append(el("span", cell[0], "cell-title"), el("span", cell[1], "cell-sub"));
      } else {
        td.textContent = cell;
      }
    });
  });
  if (summaryRow) {
    const tr = body.insertRow();
    tr.className = "avg-row";
    summaryRow.forEach(cell => {
      const td = tr.insertCell();
      td.textContent = cell;
    });
  }
  wrap.append(t);
  return wrap;
}

function renderGradeBars(s) {
  const root = $("prob");
  root.replaceChildren();
  s.probs.forEach((value, i) => {
    const row = el("div", undefined, "barrow" + (i === s.grade ? " selected" : ""));
    const label = el("div", undefined, "bar-label");
    label.append(document.createTextNode(gradeLong[i]));
    if (i === s.grade) label.append(el("span", "Selected", "pill pill-pick"));
    const track = el("div", undefined, "track"), fill = el("div", undefined, "fill");
    fill.style.width = pct(value);
    track.append(fill);
    row.append(label, track, el("b", pct(value)));
    root.append(row);
  });
}

function renderGateCheckpoints(s) {
  const root = $("gates");
  root.replaceChildren();
  let crossedCount = 0;
  s.final.forEach((value, i) => {
    const cutoff = s.gates[i];
    const crossed = value > cutoff;
    if (crossed) crossedCount += 1;
    const item = el("div", undefined, "gate-item");
    const top = el("div", undefined, "gate-top");
    const q = el("strong", GATE_QUESTIONS[i][0]);
    top.append(q, el("b", pct(value)));

    const track = el("div", undefined, "track");
    const fill = el("div", undefined, "fill");
    fill.style.width = pct(value);
    if (crossed) fill.style.background = "#152a40";
    const tick = el("span", undefined, "tick");
    tick.style.left = pct(cutoff);
    tick.title = "Cutoff " + pct(cutoff);
    track.append(fill, tick);

    const meta = el("div", undefined, "gate-meta");
    meta.append(
      el("span", GATE_QUESTIONS[i][1] + " · cutoff " + pct(cutoff)),
      el("span", crossed ? "✓ Crossed cutoff" : "Below cutoff", "pill " + (crossed ? "pill-yes" : "pill-no"))
    );
    item.append(top, track, meta);
    root.append(item);
  });
  const strip = el("div", undefined, "summary-strip");
  strip.textContent = "Result: " + crossedCount + " of 4 risk checkpoints crossed → Final Prediction: Grade " + s.grade + " (" + s.stage + ").";
  root.append(strip);
}

function zBadge(z) {
  const sign = (z >= 0 ? "+" : "") + z.toFixed(2);
  if (z >= 1.5) return ["Much higher (" + sign + ")", "pill pill-warn"];
  if (z >= 0.75) return ["Slightly higher (" + sign + ")", "pill pill-info"];
  if (z <= -1.5) return ["Much lower (" + sign + ")", "pill pill-warn"];
  if (z <= -0.75) return ["Slightly lower (" + sign + ")", "pill pill-info"];
  return ["Typical (" + sign + ")", "pill pill-yes"];
}

function stageHeading(title, sub) {
  const box = el("div", undefined, "stage-head");
  box.append(el("strong", title), el("small", sub));
  return box;
}

function render(s) {
  $("resultGrade").textContent = "Grade " + s.grade + " · " + s.stage;
  $("meta").textContent = pct(s.confidence) + " estimated probability · " + s.seconds + " s · " +
    s.models.length + " AI models · " + s.views + "-view · " + s.mode_label + " · Scan " + s.scan_id;
  $("triage").textContent = "Clinical guidance: " + s.triage;
  $("triage").dataset.level = s.grade;
  $("scaleWarning").textContent = s.scaled ? "" : "Scaler missing. The models received default zeros; normal-range comparisons are unavailable.";

  $("images").replaceChildren();
  PANEL_CAPTIONS.forEach(([title, desc], i) => {
    const fig = el("figure"), image = el("img");
    image.src = "data:image/png;base64," + s.images[i];
    image.alt = title;
    const cap = el("figcaption", title);
    cap.append(el("small", desc));
    fig.append(image, cap);
    $("images").append(fig);
  });

  const c = $("cascade");
  c.replaceChildren();
  const baseHeaders = [
    ["AI Reader Model", "Architecture & checkpoint"],
    ["Vote Share", "Model weight"],
    ["Any DR signs?", "Grade 1+ · P(y>0)"],
    ["Moderate or worse?", "Grade 2+ · P(y>1)"],
    ["Severe or worse?", "Grade 3+ · P(y>2)"],
    ["Proliferative?", "Grade 4 · P(y>3)"]
  ];
  const baseModels = s.models.filter(m => !m.specialist);
  const baseRows = baseModels.map(m => {
    const [nice] = MODEL_LABELS[m.file] || [m.family, ""];
    return [[nice, m.file], pct(m.weight), ...m.values.map(pct)];
  });
  const baseSummary = ["Combined Stage 1 Average", "100.0%", ...s.base.map(pct)];

  if (s.specialist) {
    $("cascadeLead").textContent = "Think of this like a two-step hospital referral: 4 general AI readers screen the eye first, then 3 specialist AI readers zoom in to separate Moderate, Severe, and Proliferative stages.";
    c.append(stageHeading(
      "Stage 1 — General Screening Models (4 Independent AI Readers)",
      "Each reader answers 4 progressive yes/no questions about disease severity. Higher percentages mean stronger agreement."
    ));
    c.append(buildRichTable(baseHeaders, baseRows, baseSummary));

    const handoff = el("div", undefined, "handoff-box");
    const highRisk = s.base[1] >= 0.5;
    handoff.append(
      el("strong", "Specialist Handoff — " + pct(s.base[1]) + " chance of Moderate DR or higher (Grade 2+)"),
      el("p", highRisk
        ? "The 4 general readers estimate a " + pct(s.base[1]) + " chance of referable disease (Grade 2 or worse), so they hand that " + pct(s.base[1]) + " upper-stage probability budget to 3 specialist models to decide how it splits among Moderate, Severe, and Proliferative disease."
        : "The 4 general readers see a low chance (" + pct(s.base[1]) + ") of Moderate or advanced disease. The 3 specialists still double-check the upper-stage share so severe signs are not missed.")
    );
    c.append(handoff);

    c.append(stageHeading(
      "Stage 2 — Advanced-Stage Specialist Models (Grades 2–4 Only)",
      "Trained exclusively to tell Moderate, Severe, and Proliferative eyes apart — each specialist's 3 columns always add up to 100%."
    ));
    const specHeaders = [
      ["Specialist AI Model", "Grades 2–4 expert"],
      ["Vote Share", "Model weight"],
      ["Moderate NPDR", "Grade 2"],
      ["Severe NPDR", "Grade 3"],
      ["Proliferative DR", "Grade 4"]
    ];
    const specRows = s.models.filter(m => m.specialist).map(m => {
      const [nice] = MODEL_LABELS[m.file] || [m.family, ""];
      return [[nice, m.file], pct(m.weight), ...m.values.map(pct)];
    });
    const specSummary = ["Combined Specialist Consensus", "100.0%", ...s.specialist.map(pct)];
    c.append(buildRichTable(specHeaders, specRows, specSummary));

    const blend = el("div", undefined, "blend-box");
    blend.append(
      el("p", "How the final decision was combined: For Severe (Grade 3+) and Proliferative (Grade 4) risk, the system blends 60% General Screeners + 40% Specialists (α = 0.400) before checking the 4 risk cutoffs below."),
      el("strong", "Final Combined Verdict → Grade " + s.grade + " (" + s.stage + ") with " + pct(s.confidence) + " estimated likelihood.")
    );
    c.append(blend);
  } else {
    $("cascadeLead").textContent = s.mode === "transfer"
      ? "Cross-camera hospital mode combines two IDRiD-adapted AI readers directly using standard 50% decision cutoffs (no specialist stage)."
      : "Fast screening mode runs a single primary DenseNet-121 reader using standard 50% decision cutoffs for rapid preview (~3 seconds).";
    c.append(stageHeading(
      s.mode === "transfer" ? "Cross-Camera Hospital Readers (2 Adapted Models)" : "Single Fast Screening Reader",
      "Each reader answers 4 progressive yes/no questions from mildest to most severe."
    ));
    c.append(buildRichTable(baseHeaders, baseRows, baseModels.length > 1 ? baseSummary : null));
  }

  renderGradeBars(s);
  renderGateCheckpoints(s);

  $("bio").replaceChildren();
  s.bio.forEach(b => {
    const row = el("tr");
    const tdName = el("td");
    tdName.append(el("span", BIO_FRIENDLY[b.id] || b.name, "cell-title"), el("span", b.name, "cell-sub"));
    const tdRaw = el("td", b.raw.toPrecision(4));
    const tdComp = el("td");
    if (s.scaled) {
      const [label, cls] = zBadge(b.z);
      tdComp.append(el("span", label, cls));
    } else {
      tdComp.textContent = "Unavailable";
    }
    const tdMean = el("td", b.meaning);
    row.append(tdName, tdRaw, tdComp, tdMean);
    $("bio").append(row);
  });

  ["answers","explanation","assistStatus"].forEach(id => $(id).replaceChildren());
  $("question").value = "";
  $("results").hidden = false;
  $("results").scrollIntoView({block:"start"});
}

function reply(id, data, question) {
  const box = el("div",undefined,"reply");
  if (question) box.append(el("strong",question));
  box.append(el("p",data.answer),el("small",data.badge+" "));
  data.sources.forEach(source => box.append(el("span","["+source+"]","badge")));
  if (id === "explanation") $(id).replaceChildren(box); else $(id).prepend(box);
}
async function action(work) {
  if (!scan || busy) return;
  lock(true); $("assistStatus").textContent = "Working locally on your laptop…";
  try {await work(); $("assistStatus").textContent = "";}
  catch(error) { $("assistStatus").textContent = error.message; $("error").textContent = error.message; }
  finally {lock(false);}
}
const state = () => ({scan:{scan_id:scan.scan_id},model:$("llm").value});
$("llm").onchange = () => $("explain").textContent = "Generate plain-English summary ("+$("llm").value+")";
$("explain").onclick = () => action(async () => {
  const data = await (await post("explain",state())).json(); explanation = data.answer; reply("explanation",data);
});
$("qa").onsubmit = event => {
  event.preventDefault(); const q = $("question").value.trim();
  if (q) action(async () => {
    const data = await (await post("rag_qa",{...state(),question:q})).json();
    reply("answers",data,q); $("question").value = "";
  });
};
$("pdf").onclick = () => action(async () => {
  const blob = await (await post("download_report",{...state(),explanation})).blob();
  const url = URL.createObjectURL(blob), a = el("a"); a.href=url; a.download="retinal-audit-"+scan.scan_id+".pdf";
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url),30000);
});
fetch("/api/status").then(responseOrError).then(r => r.json()).then(data => {
  $("ollama").textContent = data.ollama.includes("qwen3:1.7b") ? "qwen3:1.7b Ready" : "Offline Fallback";
}).catch(() => $("ollama").textContent="Offline Fallback");

function benchmarkChart() {
  const ns = "http://www.w3.org/2000/svg";
  function node(tag,attrs,text) {
    const n=document.createElementNS(ns,tag);
    Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
    if(text!==undefined)n.textContent=text;
    return n;
  }
  const svg=node("svg",{viewBox:"0 0 860 272",role:"img","aria-label":"Grouped F1 accuracy scores for APTOS validation and IDRiD hospital transfer."});
  const series=[[.98,.66,.82,.57,.65,.93,.75],[.79,.14,.72,.58,.64,.92,.80]];
  const colors=["#213f56","#95b2c2"];
  ["APTOS main validation (N=733)","IDRiD unseen hospital camera (N=103)"].forEach((v,i)=>{
    svg.append(node("rect",{x:38+i*295,y:8,width:13,height:13,fill:colors[i]}),node("text",{x:58+i*295,y:19,"font-size":13},v));
  });
  [0,.25,.5,.75,1].forEach(y=>{
    const h=214-y*154;
    svg.append(node("line",{x1:40,y1:h,x2:848,y2:h,stroke:"#dee6ea"}),node("text",{x:4,y:h+4,"font-size":12},y.toFixed(2)));
  });
  const labels = ["No DR","Mild*","Moderate","Severe","Proliferative","Referable (2+)","Urgent (3–4)"];
  labels.forEach((label,i)=>{
    const x=94+i*114;
    series.forEach((values,j)=>{
      const y=214-154*values[i],left=x-25+j*27;
      svg.append(node("rect",{x:left,y,width:24,height:214-y,fill:colors[j]}),node("text",{x:left+12,y:y-5,"text-anchor":"middle","font-size":11},values[i].toFixed(2)));
    });
    svg.append(node("text",{x,y:240,"font-size":12.5,"text-anchor":"middle"},label));
  });
  $("benchChart").append(svg);
}
benchmarkChart();
