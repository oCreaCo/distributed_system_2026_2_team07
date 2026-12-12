// English project deck, simulator v3.2 (same format as ../en_v2, which uses simulator v2).
// Usage: node build.js <out.pptx> [adaevolve|anneal]. The two variants share every slide except the Search section
// and differ in which method is "ours": the AdaEvolve program, or annealing run directly on the simulator.
// Style follows the reference deck (Ray OSDI'18 presentation):
// 16:9, white content slides, dark navy title/end slides, blue section eyebrow, 32pt navy titles,
// rounded white cards with a light border, footer source line + page number. Font: IBM Plex Sans.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/yeomjy/.claude/skills/synced/89ab9add-361b-40f9-a0a9-c1af08534223_adb14c45-4748-46b1-81fd-d401cd2cd3fd/pptx/scripts/apply_theme.js");
const D = require("./data.json"); // all numbers shown in the deck (simulator v3.2), see data.json "_source"
const R = D.r2;                    // 12-10 revision: wide held-out set, 20 new networks, A100 runs, annealing (see "_source_r2")
const VARIANT = process.argv[3] === "anneal" ? "anneal" : "adaevolve";
const OURS = VARIANT === "anneal"
  ? { key: "anneal", short: "Annealing", label: "Ours (annealing)" }
  : { key: "ours", short: "AdaEvolve", label: "Ours (AdaEvolve)" };

const FONT = "IBM Plex Sans";
const HEX = {
  navy: "14203A", ink: "2B3346", muted: "434C60", blue: "1B5FD1", orange: "B8480F",
  border: "C3CAD6", tint: "EDF0F5", tintBlue: "E4ECFA", dark: "101A30", paleOrange: "FFB37E", white: "FFFFFF",
  gray: "9AA5BA",
};
const THEME = {
  name: "Team07 Placement", headFontFace: FONT, bodyFontFace: FONT,
  colors: {
    dk1: HEX.navy, lt1: HEX.white, dk2: HEX.dark, lt2: HEX.tint,
    accent1: HEX.blue, accent2: HEX.orange, accent3: HEX.border, accent4: HEX.muted, accent5: HEX.tintBlue,
    accent6: HEX.paleOrange, hlink: HEX.blue, folHlink: HEX.muted,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in, same as the reference
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = `Measure, Model, ${VARIANT === "anneal" ? "Search" : "Evolve"}: GPU Placement for Geo-Distributed Training`;
const C = pres.SchemeColor;
const COL = {
  navy: C.text1, white: C.background1, dark: C.text2, tint: C.background2,
  blue: C.accent1, orange: C.accent2, border: C.accent3, muted: C.accent4, tintBlue: C.accent5, paleOrange: C.accent6,
};
// body text (2B3346) and gray marks are not theme slots; they stay hex
const INK = HEX.ink, GRAY = HEX.gray;

const X0 = 0.89, XR = 12.44, CW = XR - X0;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "CONTENT", background: { color: COL.white },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: X0, y: 0.89, w: CW, h: 0.32, fontSize: 15, bold: true, color: COL.blue, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 1.21, w: CW, h: 0.62, fontSize: 32, bold: true, color: COL.navy, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "source", type: "body", x: X0, y: 6.82, w: 10.0, h: 0.28, fontSize: 12, color: COL.muted, margin: 0, valign: "top" }, text: "" } },
  ],
  slideNumber: { x: 11.94, y: 6.82, w: 0.5, h: 0.28, fontSize: 12, color: COL.muted, align: "right", fontFace: FONT },
});
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: COL.dark },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: X0, y: 2.0, w: CW, h: 0.32, fontSize: 15, bold: true, color: COL.paleOrange, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 2.5, w: CW, h: 1.5, fontSize: 40, bold: true, color: COL.white, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: X0, y: 4.3, w: CW, h: 0.6, fontSize: 24, color: COL.border, margin: 0, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "END_DARK", background: { color: COL.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 3.2, w: CW, h: 0.9, fontSize: 48, bold: true, color: COL.white, margin: 0, align: "center", valign: "middle" }, text: "" } },
  ],
});

// ---------- building blocks ----------
function content(section, eyebrow, title, source) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(eyebrow, { placeholder: "eyebrow" });
  s.addText(title, { placeholder: "title" });
  if (source) s.addText(source, { placeholder: "source" });
  return s;
}
const tb = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontFace: FONT, color: INK, fontSize: 18, valign: "top" }, o));
function card(s, x, y, w, h, { label, head, body, accent = false, fill = COL.white, labelColor } = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: accent ? COL.blue : COL.border, width: 1 } });
  let cy = y + 0.2;
  if (label) { tb(s, label, { x: x + 0.25, y: cy, w: w - 0.5, h: 0.3, fontSize: 15, bold: true, color: labelColor || (accent ? COL.blue : COL.muted), charSpacing: 1 }); cy += 0.36; }
  if (head) { tb(s, head, { x: x + 0.25, y: cy, w: w - 0.5, h: 0.42, fontSize: 22, bold: true, color: COL.navy }); cy += 0.48; }
  if (body) tb(s, body, { x: x + 0.25, y: cy, w: w - 0.5, h: y + h - cy - 0.15, fontSize: head && h < 1.5 ? 16 : 18, color: INK, paraSpaceAfter: 4 }); // one body line fits under a head in a short card
}
function numDot(s, x, y, n, d = 0.36, color = COL.blue) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color } });
  tb(s, String(n), { x, y, w: d, h: d, fontSize: 15, bold: true, color: COL.white, align: "center", valign: "middle" });
}
function arrow(s, x1, y1, x2, y2, color = COL.muted, width = 2, dash) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, line: { color, width, endArrowType: "triangle" } };
  if (dash) o.line.dashType = dash;
  if (x2 < x1) o.flipH = true;
  if (y2 < y1) o.flipV = true;
  s.addShape(pres.shapes.LINE, o);
}
function line(s, x1, y1, x2, y2, color, width, dash) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, line: { color, width } };
  if (dash) o.line.dashType = dash;
  if ((x2 < x1) !== (y2 < y1)) o.flipV = true;
  s.addShape(pres.shapes.LINE, o);
}
function box(s, x, y, w, h, text, { fill = COL.tintBlue, color = COL.navy, size = 15, bold = true, lineColor } = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: { color: lineColor || fill, width: 1 } });
  tb(s, text, { x, y, w, h, fontSize: size, bold, color, align: "center", valign: "middle" });
}
function takeaway(s, y, runs, h = 0.45) {
  tb(s, runs, { x: X0, y, w: CW, h, fontSize: 22, color: COL.navy });
}
const b = (text, color) => ({ text, options: Object.assign({ bold: true }, color ? { color } : {}) });
const t = (text) => ({ text, options: {} });
const chartText = { catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT, dataLabelFontFace: FONT, legendFontFace: FONT, titleFontFace: FONT };
const chartFrame = Object.assign({
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 15, valAxisLabelFontSize: 13,
  valGridLine: { color: "E3E8F0", size: 1 }, catGridLine: { style: "none" }, dataLabelFontSize: 14, dataLabelColor: HEX.navy,
  catAxisLineShow: true, valAxisLineShow: false, catAxisLineColor: HEX.border,
}, chartText);

const SRC_DTFM = "DT-FM: Yuan et al., “Decentralized Training of Foundation Models in Heterogeneous Environments,” NeurIPS ’22";
const SEC = ["Introduction", "Approach", "Measure", "Model", "Search", "Results: real GPUs", "Results: simulator", "Summary"];
// corner tag that says where a slide's numbers come from
const tag = (s, text, fill, color) => box(s, XR - 2.75, 0.55, 2.75, 0.4, text, { fill, color, size: 13 });
const simTag = (s) => tag(s, "SIMULATOR SCORES", COL.tintBlue, COL.blue);
const measTag = (s) => tag(s, "MEASURED ON A100 GPUS", COL.orange, COL.white);

// ======================= slides =======================
// 1. Title
pres.addSection({ title: SEC[0] });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: SEC[0] });
  s.addText("DISTRIBUTED SYSTEMS 2026-2 · TEAM 07", { placeholder: "eyebrow" });
  s.addText(`Measure, Model, ${VARIANT === "anneal" ? "Search" : "Evolve"}:\nGPU Placement for Geo-Distributed Training`, { placeholder: "title" });
  s.addText("Faster training across regions", { placeholder: "subtitle" });
}

// 2. Results at a glance
{
  const s = content(SEC[0], "RESULTS AT A GLANCE", "What we achieved", null);
  const stats = [
    [`${R.a100m[OURS.key].geo_4x2.toFixed(2)}×`, "faster real training than DT-FM", `8 A100 GPUs, measured (${R.a100m[OURS.key].geo_2x4.toFixed(2)}× with 4 replicas)`],
    [`${R.wide[OURS.key].all.toFixed(2)}×`, "faster than DT-FM’s placement", `${R.wide.n} unseen networks of 8–128 GPUs (simulator)`],
    [`${D.validation.pairs_pct}%`, "of placement pairs ordered right", `by our simulator; DT-FM’s cost model: ${D.validation.cm_pairs_pct}%`],
  ];
  const w = 3.65, gap = (CW - 3 * w) / 2, y = 2.1, h = 3.0;
  stats.forEach(([big, head, body], i) => {
    const x = X0 + i * (w + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: i === 0 ? COL.tintBlue : COL.white }, line: { color: i === 0 ? COL.blue : COL.border, width: 1 } });
    tb(s, big, { x: x + 0.3, y: y + 0.3, w: w - 0.6, h: 1.0, fontSize: 60, bold: true, color: i === 0 ? COL.orange : COL.navy });
    tb(s, head, { x: x + 0.3, y: y + 1.45, w: w - 0.6, h: 0.75, fontSize: 20, bold: true, color: COL.navy });
    tb(s, body, { x: x + 0.3, y: y + 2.2, w: w - 0.6, h: 0.7, fontSize: 15, color: COL.muted });
  });
  takeaway(s, 5.6, [t("How: "), b("measure", COL.blue), t(" real training → "), b("model", COL.blue), t(" it in a simulator → "), b("search", COL.blue), t(VARIANT === "anneal" ? " placements on the simulator → " : " with an LLM-evolved algorithm → "), b("verify", COL.blue)]);
}

// 3. Parallel training
{
  const s = content(SEC[0], "BACKGROUND", "Large models are trained across many GPUs", "Model: GPT-3 XL (24 layers), as in DT-FM · 128 micro-batches per iteration");
  const gx = 2.1, gy = 2.8, bw = 0.95, bh = 0.62, dx = 1.5, dy = 1.4;
  const right = gx + 3 * dx + bw;
  // one pipeline (a replica) = a tinted band; one data-parallel group (a stage) = a dashed outline around its column
  for (let r = 0; r < 2; r++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0, y: gy + r * dy - 0.17, w: right + 0.33 - X0, h: bh + 0.34, rectRadius: 0.1, fill: { color: COL.tintBlue }, line: { color: COL.blue, width: 1.5 } });
    tb(s, `Replica ${r}`, { x: X0 + 0.1, y: gy + r * dy, w: 0.85, h: bh, fontSize: 14, bold: true, color: COL.blue, valign: "middle" });
  }
  for (let st = 0; st < 4; st++) {
    tb(s, `Stage ${st}`, { x: gx + st * dx - 0.1, y: gy - 0.78, w: bw + 0.2, h: 0.3, fontSize: 14, bold: true, color: COL.orange, align: "center" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: gx + st * dx - 0.1, y: gy - 0.42, w: bw + 0.2, h: dy + bh + 0.84, rectRadius: 0.1, fill: { color: COL.white, transparency: 100 }, line: { color: COL.orange, width: 2, dashType: "dash" } });
    line(s, gx + st * dx + bw / 2, gy + bh + 0.04, gx + st * dx + bw / 2, gy + dy - 0.04, COL.orange, 3, "dash");
  }
  for (let r = 0; r < 2; r++) for (let st = 0; st < 4; st++) {
    box(s, gx + st * dx, gy + r * dy, bw, bh, "GPU", { fill: COL.white, lineColor: COL.navy, color: COL.navy });
    if (st < 3) arrow(s, gx + st * dx + bw + 0.04, gy + r * dy + bh / 2, gx + (st + 1) * dx - 0.04, gy + r * dy + bh / 2, COL.blue, 2.5);
  }
  // legend
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0, y: 5.68, w: 0.6, h: 0.26, rectRadius: 0.05, fill: { color: COL.tintBlue }, line: { color: COL.blue, width: 1.5 } });
  tb(s, [b("PP group", COL.blue), t(" = one replica: activations, every micro-batch (8 MB)")], { x: X0 + 0.75, y: 5.65, w: 6.2, h: 0.32, fontSize: 15 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0, y: 6.13, w: 0.6, h: 0.26, rectRadius: 0.05, fill: { color: COL.white }, line: { color: COL.orange, width: 2, dashType: "dash" } });
  tb(s, [b("DP group", COL.orange), t(" = one stage: gradient sync, every iteration (100s of MB)")], { x: X0 + 0.75, y: 6.1, w: 6.2, h: 0.32, fontSize: 15 });
  card(s, 8.1, 2.0, XR - 8.1, 1.95, { label: "PIPELINE PARALLELISM (PP)", head: "Split layers into stages", body: "Each micro-batch flows stage 0 → 1 → … in a pipeline" });
  card(s, 8.1, 4.15, XR - 8.1, 1.95, { label: "DATA PARALLELISM (DP)", head: "Replicate the pipeline", body: "GPUs of one stage sync gradients through replica 0" });
}

// 4. Placement problem
{
  const s = content(SEC[0], "BACKGROUND", "Where GPUs sit sets the training speed", "Illustrative example; intra-region links 1–5 ms");
  const R = [{ n: "Seoul", x: 0.95, y: 2.2 }, { n: "Tokyo", x: 4.55, y: 2.2 }, { n: "Ireland", x: 2.75, y: 4.55 }];
  const RW = 2.5, RH = 1.45;
  const ctr = (r) => [r.x + RW / 2, r.y + RH / 2];
  [[0, 1, "30 ms"], [0, 2, "120 ms"], [1, 2, "110 ms"]].forEach(([a, c, lab]) => {
    const [x1, y1] = ctr(R[a]), [x2, y2] = ctr(R[c]);
    line(s, x1, y1, x2, y2, COL.orange, 3);
    tb(s, lab, { x: (x1 + x2) / 2 - 0.65, y: (y1 + y2) / 2 - 0.42, w: 1.3, h: 0.34, fontSize: 16, bold: true, color: COL.orange, align: "center", fill: { color: COL.white } });
  });
  R.forEach((r) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: r.x, y: r.y, w: RW, h: RH, rectRadius: 0.12, fill: { color: COL.tint }, line: { color: COL.border, width: 1 } });
    tb(s, r.n, { x: r.x + 0.2, y: r.y + 0.12, w: RW - 0.4, h: 0.32, fontSize: 16, bold: true, color: COL.navy });
    for (let i = 0; i < 4; i++) s.addShape(pres.shapes.RECTANGLE, { x: r.x + 0.27 + i * 0.52, y: r.y + 0.62, w: 0.4, h: 0.4, fill: { color: COL.blue }, line: { color: COL.blue } });
  });
  const rows = [["Topology", "Delay and bandwidth between every pair of GPUs"], ["Placement", "Which GPU takes which (stage, replica) slot"], ["Goal", "Minimize the time of one training iteration"]];
  rows.forEach(([h, d], i) => {
    const y = 2.1 + i * 1.08;
    numDot(s, 7.9, y + 0.04, i + 1);
    tb(s, h, { x: 8.42, y, w: 4.0, h: 0.4, fontSize: 22, bold: true, color: COL.navy });
    tb(s, d, { x: 8.42, y: y + 0.42, w: 4.0, h: 0.6, fontSize: 18 });
  });
  takeaway(s, 6.15, [t("64 GPUs → 64! placements: "), b("too many to try, so we need a search", COL.blue)]);
}

// 5. DT-FM
{
  const s = content(SEC[0], "BACKGROUND", "DT-FM: a cost model plus a genetic algorithm", SRC_DTFM);
  const y = 2.25, h = 1.2;
  box(s, X0, y, 1.9, h, "Topology", { fill: COL.tint });
  arrow(s, X0 + 1.95, y + h / 2, X0 + 2.45, y + h / 2);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0 + 2.5, y, w: 3.4, h, rectRadius: 0.06, fill: { color: COL.tintBlue }, line: { color: COL.tintBlue } });
  tb(s, [b("Cost model", COL.navy), { text: "\ncomm. time = delay + size ÷ bandwidth", options: { fontSize: 16, color: INK } }], { x: X0 + 2.6, y: y + 0.2, w: 3.2, h: h - 0.3, fontSize: 18, align: "center" });
  arrow(s, X0 + 5.95, y + h / 2, X0 + 6.45, y + h / 2);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0 + 6.5, y, w: 3.0, h, rectRadius: 0.06, fill: { color: COL.tintBlue }, line: { color: COL.tintBlue } });
  tb(s, [b("Genetic algorithm", COL.navy), { text: "\nmix candidate placements, keep the cheapest", options: { fontSize: 16, color: INK } }], { x: X0 + 6.6, y: y + 0.2, w: 2.8, h: h - 0.3, fontSize: 18, align: "center" });
  arrow(s, X0 + 9.55, y + h / 2, X0 + 10.05, y + h / 2);
  box(s, X0 + 10.1, y, CW - 10.1, h, "Placement", { fill: COL.tint });
  card(s, X0, 4.0, CW / 2 - 0.15, 1.95, { label: "QUESTION 1", head: "Does the cost model predict real training time?", accent: true });
  card(s, X0 + CW / 2 + 0.15, 4.0, CW / 2 - 0.15, 1.95, { label: "QUESTION 2", head: "Is there a better search algorithm for the same goal?", accent: true });
}

// 6. Overview
pres.addSection({ title: SEC[1] });
{
  const s = content(SEC[1], "OUR APPROACH", "Measure, model, search, verify", null);
  const items = [
    ["1", "Measure", "real DT-FM training on 8 A100 GPUs over an emulated wide-area network"],
    ["2", "Model", "a simulator fitted to those runs, fast enough for thousands of placements"],
    ["3", "Search", VARIANT === "anneal" ? "simulated annealing over placements, scored by the simulator" : "an LLM evolves the placement program, scored by the simulator"],
    ["4", "Verify", "on many simulated networks, and again on real GPUs"],
  ];
  const w = 2.55, gap = (CW - 4 * w) / 3, y = 2.2, h = 2.95;
  items.forEach(([tag, head, body], i) => {
    const x = X0 + i * (w + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: COL.white }, line: { color: COL.border, width: 1 } });
    tb(s, tag, { x: x + 0.25, y: y + 0.2, w: 1.0, h: 0.45, fontSize: 26, bold: true, color: COL.orange });
    tb(s, head, { x: x + 0.25, y: y + 0.72, w: w - 0.5, h: 0.75, fontSize: 22, bold: true, color: COL.navy });
    tb(s, body, { x: x + 0.25, y: y + 1.5, w: w - 0.5, h: 1.0, fontSize: 16 });
    if (i < 3) arrow(s, x + w + 0.06, y + h / 2, x + w + gap - 0.06, y + h / 2, COL.muted, 2.5);
  });
  takeaway(s, 5.6, [t("Question 1 → "), b("steps 1–2", COL.blue), t("      Question 2 → "), b("steps 3–4", COL.blue)]);
}

// 7. C1 setup
pres.addSection({ title: SEC[2] });
{
  const s = content(SEC[2], "STEP 1 · MEASURE", "An emulated wide-area network on 8 A100 GPUs", "Linux tc / netem on every pod; DT-FM training code and GA unchanged");
  const cx = 3.9, cy = 4.15, rad = 1.75;
  const P = [...Array(8).keys()].map((i) => { const a = (i / 8) * 2 * Math.PI - Math.PI / 2; return [cx + rad * Math.cos(a), cy + rad * Math.sin(a)]; });
  [[0, 3], [1, 5], [2, 6], [4, 7], [0, 5], [3, 6], [1, 2]].forEach(([a, c]) => line(s, P[a][0], P[a][1], P[c][0], P[c][1], COL.orange, 2));
  P.forEach(([x, y]) => box(s, x - 0.45, y - 0.24, 0.9, 0.48, "A100", { fill: COL.navy, color: COL.white, size: 14 }));
  tb(s, "delay + bandwidth on each link (only some drawn)", { x: X0, y: 6.25, w: 6.2, h: 0.32, fontSize: 15, color: COL.muted });
  card(s, 7.6, 2.0, XR - 7.6, 1.35, { label: "LINK SHAPING", body: "Per GPU pair delay and bandwidth with tc" });
  card(s, 7.6, 3.5, XR - 7.6, 1.35, { label: "DT-FM AS IS", body: "Original training code and genetic algorithm" });
  card(s, 7.6, 5.0, XR - 7.6, 1.35, { label: "MEASUREMENT", body: "137 training runs, repeatable to 0.01%", accent: true });
}

// 8. C1 finding
{
  const s = content(SEC[2], "STEP 1 · MEASURE", "Far links are slower than their bandwidth", "Concept plot (not to scale)");
  // concept plot: x = round-trip delay, y = effective bandwidth
  const ox = 1.45, oy = 5.85, pw = 5.6, ph = 3.45;
  arrow(s, ox, oy, ox + pw, oy, COL.navy, 2); arrow(s, ox, oy, ox, oy - ph, COL.navy, 2);
  tb(s, "round-trip delay →", { x: ox + pw - 2.6, y: oy + 0.1, w: 2.6, h: 0.32, fontSize: 16, color: COL.muted, align: "right" });
  tb(s, "effective bandwidth →", { x: ox - 0.35 - 1.6, y: oy - ph / 2 - 0.2, w: 3.2, h: 0.4, fontSize: 16, color: COL.muted, rotate: 270, align: "center" });
  line(s, ox + 0.1, oy - ph + 0.6, ox + pw - 0.2, oy - ph + 0.6, GRAY, 3, "dash");
  tb(s, "cost model: constant", { x: ox + pw - 3.0, y: oy - ph + 0.15, w: 2.8, h: 0.34, fontSize: 16, bold: true, color: COL.muted, align: "right" });
  // 1/x curve via short segments
  const pts = []; for (let i = 0; i <= 24; i++) { const u = 0.35 + (i / 24) * 4.9; pts.push([ox + 0.1 + u, oy - Math.min(ph - 0.6, 1.25 / (u / 1.0)) ]); }
  const flat = ph - 0.6; let first = true;
  for (let i = 0; i < pts.length - 1; i++) { const y1 = Math.max(pts[i][1], oy - flat), y2 = Math.max(pts[i + 1][1], oy - flat); if (first) { line(s, ox + 0.1, oy - flat, pts[0][0], y1, COL.orange, 4); first = false; } line(s, pts[i][0], y1, pts[i + 1][0], y2, COL.orange, 4); }
  tb(s, "measured: window ÷ RTT", { x: ox + 2.4, y: oy - 1.35, w: 3.0, h: 0.34, fontSize: 16, bold: true, color: COL.orange });
  card(s, 7.75, 2.0, XR - 7.75, 1.35, { label: "OBSERVATION", body: [t("1 Gbit link, delay 10 → 50 ms: "), b("2× iteration time")] });
  card(s, 7.75, 3.5, XR - 7.75, 1.35, { label: "CAUSE", body: "TCP window caps data in flight: effective bandwidth ≈ window ÷ RTT" });
  card(s, 7.75, 5.0, XR - 7.75, 1.35, { label: "CONSEQUENCE", body: `DT-FM’s cost model orders only ${D.validation.cm_pairs_pct}% of placement pairs right`, accent: true });
}

// ---------- Model: simulator design (two slides), comparison with DT-FM's cost model, validation ----------
pres.addSection({ title: SEC[3] });
// Simulator design 1/2: the pipeline, one micro-batch at a time
{
  const s = content(SEC[3], "STEP 2 · MODEL · SIMULATOR DESIGN 1 / 2", "The simulator follows every micro-batch", "One phase (forward or backward) of one replica: 64 micro-batches, 4 stages · link constants are Linux TCP defaults, not fitted");
  // timeline: rows = stages, boxes = micro-batches; the first one fills the pipeline, the rest arrive one period apart
  const lx = 2.0, ty = 2.45, rh = 0.62, bw = 0.52, fillStep = 0.62, period = 0.95;
  for (let st = 0; st < 4; st++) {
    tb(s, `stage ${st}`, { x: X0, y: ty + st * rh + 0.1, w: 1.0, h: 0.3, fontSize: 14, bold: true, color: COL.muted });
    line(s, lx, ty + st * rh + rh - 0.06, lx + 5.0, ty + st * rh + rh - 0.06, COL.border, 1);
    for (let m = 0; m < 4; m++) {
      const x = lx + st * fillStep + m * period;
      if (x + bw > lx + 5.0) continue;
      box(s, x, ty + st * rh + 0.06, bw, rh - 0.2, m === 3 ? "…" : String(m + 1), { fill: m === 0 ? COL.orange : COL.tintBlue, color: m === 0 ? COL.white : COL.navy, size: 13 });
    }
  }
  arrow(s, lx, ty + 4 * rh + 0.12, lx + 5.0, ty + 4 * rh + 0.12, COL.navy, 1.5);
  tb(s, "time →", { x: lx + 4.1, y: ty + 4 * rh + 0.17, w: 0.9, h: 0.28, fontSize: 13, color: COL.muted, align: "right" });
  // fill and period brackets
  line(s, lx, ty - 0.12, lx + 3 * fillStep + bw, ty - 0.12, COL.orange, 2.5);
  tb(s, "fill: first micro-batch crosses every hop", { x: lx, y: ty - 0.45, w: 4.2, h: 0.3, fontSize: 14, bold: true, color: COL.orange });
  line(s, lx + 3 * fillStep, ty + 4 * rh + 0.55, lx + 3 * fillStep + period, ty + 4 * rh + 0.55, COL.blue, 2.5);
  tb(s, "period P: gap to the next one", { x: lx - 1.1, y: ty + 4 * rh + 0.4, w: 2.9, h: 0.3, fontSize: 14, bold: true, color: COL.blue, align: "right" });
  tb(s, [b("Phase time"), t(" = 63 × "), b("P", COL.blue), t(" + compute + "), b("fill", COL.orange)], { x: X0, y: 5.95, w: 6.4, h: 0.4, fontSize: 20, color: COL.navy });
  card(s, 7.55, 2.0, XR - 7.55, 1.3, { label: "ONE LINK, ONE 8 MB MESSAGE", body: "8 MB × max(1 ÷ bandwidth, RTT ÷ 4 MB): TCP keeps at most 4 MB in flight" });
  card(s, 7.55, 3.42, XR - 7.55, 1.62, { label: "PERIOD P = THE SLOWEST OF", body: "a stage’s compute · a link’s transfer · a stage’s compute plus the round trips of both its links", labelColor: COL.blue });
  card(s, 7.55, 5.16, XR - 7.55, 1.34, { label: "FILL", body: "14 × the sum of hop delays (TCP slow start)", labelColor: COL.orange });
}
// Simulator design 2/2: one iteration, and what is fitted
{
  const s = content(SEC[3], "STEP 2 · MODEL · SIMULATOR DESIGN 2 / 2", "One iteration: pipelines, then gradient sync", "Iteration = 2 accumulation steps × (forward + backward) + optimizer step with gradient sync · compute and overlap fitted to 120 measured runs");
  // iteration timeline
  const x0 = X0, y0 = 2.5, hh = 0.62, seg = [["forward", 1.15, COL.tintBlue], ["backward", 1.45, COL.tintBlue], ["forward", 1.15, COL.tintBlue], ["backward", 1.45, COL.tintBlue]];
  let x = x0;
  seg.forEach(([name, w, fill]) => { box(s, x, y0, w - 0.05, hh, name, { fill, size: 14 }); x += w; });
  box(s, x, y0, 1.25, hh, "optimizer", { fill: COL.navy, color: COL.white, size: 14 });
  box(s, x, y0 + hh + 0.08, 0.95, hh, "grad sync", { fill: COL.orange, color: COL.white, size: 14 });
  tb(s, "slowest replica sets each phase", { x: x0, y: y0 - 0.4, w: 5.2, h: 0.3, fontSize: 14, color: COL.muted });
  tb(s, "run together", { x: x - 0.1, y: y0 - 0.4, w: 1.6, h: 0.3, fontSize: 14, color: COL.muted });
  arrow(s, x0, y0 + 2 * hh + 0.3, x + 1.3, y0 + 2 * hh + 0.3, COL.navy, 1.5);
  tb(s, "one iteration →", { x: x0, y: y0 + 2 * hh + 0.35, w: 3, h: 0.28, fontSize: 13, color: COL.muted });
  // gradient chain sketch
  const gy = 5.15, gx = x0 + 0.1, gd = 1.25;
  tb(s, "Gradient sync of one stage: a chain over its replicas, reduce then broadcast", { x: x0, y: gy - 0.5, w: 6.4, h: 0.3, fontSize: 14, bold: true, color: COL.navy });
  for (let i = 0; i < 4; i++) {
    s.addShape(pres.shapes.OVAL, { x: gx + i * gd, y: gy, w: 0.5, h: 0.5, fill: { color: COL.white }, line: { color: COL.navy, width: 2 } });
    if (i < 3) line(s, gx + i * gd + 0.5, gy + 0.25, gx + (i + 1) * gd, gy + 0.25, i === 1 ? COL.orange : GRAY, i === 1 ? 6 : 2.5);
  }
  tb(s, "slowest link", { x: gx + gd + 0.3, y: gy + 0.55, w: 1.5, h: 0.28, fontSize: 13, bold: true, color: COL.orange, align: "center" });
  tb(s, [t("time = gradient bytes ÷ "), b("slowest chain link", COL.orange), t(" + sum of chain delays")], { x: x0, y: gy + 0.95, w: 6.4, h: 0.32, fontSize: 15 });
  card(s, 7.55, 2.0, XR - 7.55, 1.32, { label: "PIPELINES", body: "Each phase waits for its slowest replica: one bad pipeline decides" });
  card(s, 7.55, 3.44, XR - 7.55, 1.32, { label: "GRADIENT SYNC", body: "Overlaps the CPU optimizer step: only the longer one counts in full" });
  card(s, 7.55, 4.88, XR - 7.55, 1.62, { label: "FITTED TO MEASUREMENTS", body: "Only compute, optimizer and overlap; the network part has no fitted parameter", accent: true });
}
// Cost model vs simulator, side by side
{
  const s = content(SEC[3], "STEP 2 · MODEL", "DT-FM’s cost model and our simulator, side by side", "Cost model: DT-FM scheduler source (gradient cost + 2 × pipeline cost) · errors: per network, on the same 120 measured runs");
  const rows = [
    ["", "DT-FM cost model", "Our simulator"],
    ["One link", "delay + size ÷ bandwidth", "same, but TCP keeps ≤ 4 MB in flight: far links are slower"],
    ["Pipeline", "one transfer per stage pair; slowest link, summed over stages", "64 micro-batches in a row: slowest cycle × 63, plus every hop’s delay"],
    ["Gradient sync", "every GPU pair inside a stage; slowest GPU", "reduce + broadcast chain, as the training code runs it; overlaps the optimizer"],
    ["Compute", "not modeled", "per stage, fitted to measured runs"],
    ["Output", "a cost, used only to rank", "seconds per iteration"],
    ["Checked against real runs", `time error ${D.validation.cost_err_lo}–${D.validation.cost_err_hi}%`, `time error ${D.validation.sim_err_lo}–${D.validation.sim_err_hi}%`],
  ];
  const cell = (text, o = {}) => ({ text, options: Object.assign({ fontFace: FONT, fontSize: 15, color: INK, valign: "middle", margin: [0.06, 0.14, 0.06, 0.14], border: [{ type: "none" }, { type: "none" }, { type: "solid", color: HEX.border, pt: 1 }, { type: "none" }] }, o) });
  const tbl = rows.map((r, i) => r.map((c, j) => {
    if (i === 0) return cell(c, { bold: true, fontSize: 16, color: j === 2 ? HEX.blue : HEX.navy, fill: { color: j === 2 ? HEX.tintBlue : HEX.tint } });
    if (j === 0) return cell(c, { bold: true, color: HEX.navy });
    return cell(c, Object.assign(j === 2 ? { fill: { color: "F4F7FD" } } : {}, i === rows.length - 1 ? { bold: true, color: j === 2 ? HEX.blue : HEX.navy } : {}));
  }));
  s.addTable(tbl, { x: X0, y: 2.0, w: CW, colW: [2.35, 4.2, CW - 6.55], rowH: [0.42, 0.58, 0.62, 0.62, 0.46, 0.46, 0.56] });
  takeaway(s, 6.1, [t("The cost model sees "), b("bandwidth", COL.blue), t("; real training time follows "), b("delay", COL.orange)]);
}
// Validation
{
  const v = D.validation;
  const s = content(SEC[3], "STEP 2 · MODEL", `Simulator vs DT-FM’s cost model: ${Math.round(v.pairs_pct)}% vs ${v.cm_pairs_pct}%`, "Same 120 measured runs and pairs for both; the simulator predicts each network from a fit without it");
  tb(s, "Placement pairs ordered right (faster of two)", { x: X0, y: 2.0, w: 6.8, h: 0.34, fontSize: 16, bold: true, color: COL.muted });
  s.addChart(pres.charts.BAR, [
    { name: "pairs", labels: ["DT-FM cost model", "Our simulator"], values: [v.cm_pairs_pct, Math.round(v.pairs_pct)] },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.4, w: 6.6, h: 3.0, barDir: "bar", chartColors: [HEX.gray, HEX.blue],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"", showLegend: false, showValue: true, dataLabelFormatCode: "0\"%\"", dataLabelPosition: "outEnd", dataLabelFontSize: 18,
    barGapWidthPct: 50, catAxisOrientation: "maxMin",
  }));
  tb(s, [t("coin flip = 50% · cost model ties "), b(String(v.cm_tied_pairs)), t(` of ${v.pairs.split("/")[1].trim()} pairs`)], { x: X0, y: 5.55, w: 6.6, h: 0.35, fontSize: 15, color: COL.muted });
  card(s, 7.9, 2.0, XR - 7.9, 2.05, { label: "BEST PICK", head: `${v.top1_mean}% vs ${v.cm_top1_mean}%`, body: `slower than the fastest placement, ours vs cost model (max ${Math.round(v.top1_max)}% vs ${v.cm_top1_max}%)`, accent: true });
  card(s, 7.9, 4.25, XR - 7.9, 2.05, { label: "TIME ERROR", head: `${v.sim_err_lo}–${v.sim_err_hi}% vs ${v.cost_err_lo}–${v.cost_err_hi}%`, body: "our simulator vs DT-FM’s cost model, per network" });
}

// ---------- Search ----------
pres.addSection({ title: SEC[4] });
const trainBars = (s, oursTrain) => {
  const r = D.train;
  const labels = ["DT-FM (original)", "Random search", "Starting program", "DT-FM GA + our simulator", OURS.label];
  const vals = [1.0, r.random, r.seed, r.ga_sim, oursTrain];
  s.addChart(pres.charts.BAR, [{ name: "score", labels, values: vals }], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.4, h: 4.45, barDir: "bar", chartColors: [HEX.navy, HEX.gray, HEX.gray, HEX.blue, HEX.orange],
    valAxisMinVal: 0.8, valAxisMaxVal: 1.3, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", showLegend: false, barGapWidthPct: 45, catAxisOrientation: "maxMin",
  }));
};
if (VARIANT === "adaevolve") {
  const o = R.ours;
  // method
  {
    const s = content(SEC[4], "STEP 3 · SEARCH", "The LLM edits a placement program, not a placement", "SkyDiscover, AdaEvolve search strategy · LLM: DeepSeek V4.1 Flash via OpenRouter");
    const cx = X0 + 3.25, top = 2.15;
    box(s, cx - 1.45, top, 2.9, 0.95, "LLM\nedits the program", { fill: COL.navy, color: COL.white, size: 16 });
    box(s, cx + 0.5, top + 2.05, 2.75, 0.95, "Evaluator\nruns it on 12 topologies", { fill: COL.tintBlue, size: 16 });
    box(s, cx - 3.25, top + 2.05, 2.75, 0.95, "Search strategy\npicks parent + direction", { fill: COL.tintBlue, size: 16 });
    arrow(s, cx + 1.45, top + 0.5, cx + 1.9, top + 2.0, COL.blue, 2.5);
    tb(s, "program", { x: cx + 1.85, y: top + 0.75, w: 1.4, h: 0.3, fontSize: 15, color: COL.blue, bold: true });
    arrow(s, cx + 0.45, top + 2.52, cx - 0.45, top + 2.52, COL.blue, 2.5);
    tb(s, "score", { x: cx - 0.5, y: top + 2.1, w: 1.0, h: 0.3, fontSize: 15, color: COL.blue, bold: true, align: "center" });
    arrow(s, cx - 1.9, top + 2.0, cx - 1.45, top + 0.5, COL.blue, 2.5);
    tb(s, "prompt", { x: cx - 3.2, y: top + 0.75, w: 1.3, h: 0.3, fontSize: 15, color: COL.blue, bold: true, align: "right" });
    tb(s, "simulator = fast scorer", { x: cx + 0.5, y: top + 3.08, w: 2.75, h: 0.3, fontSize: 14, color: COL.muted, align: "center" });
    card(s, 8.1, 2.0, XR - 8.1, 1.05, { label: "PROGRAM", body: "Topology in, placement out" });
    card(s, 8.1, 3.17, XR - 8.1, 1.05, { label: "BUDGET", body: "2,000 simulator calls, 30 s" });
    card(s, 8.1, 4.34, XR - 8.1, 1.05, { label: "PROMPT", body: "Explains how the simulator works" });
    card(s, 8.1, 5.51, XR - 8.1, 1.05, { label: "SCORE", body: "Geomean speedup over DT-FM", accent: true });
  }
  // search networks
  {
    const s = content(SEC[4], "STEP 3 · SEARCH", `The evolved program is ${o.train.toFixed(2)}× faster than DT-FM`, "× faster than DT-FM’s placement, 12 networks used in the search (simulator); same 2,000-call budget for every searcher");
    simTag(s); trainBars(s, o.train);
    card(s, 8.7, 2.0, XR - 8.7, 2.05, { label: "VS ORIGINAL DT-FM", head: `${o.train.toFixed(2)}× · ${o.heldout.toFixed(2)}× held-out`, body: "12 search networks · 12 held-out networks of the same sizes", accent: true });
    card(s, 8.7, 4.25, XR - 8.7, 2.2, { label: "WHERE IT COMES FROM", head: `${D.train.ga_sim.toFixed(2)}× + ${((o.train_vs_ga - 1) * 100).toFixed(1)}%`, body: "our simulator in place of the cost model (same GA), then the evolved algorithm" });
  }
  // curve
  {
    const labels = D.curve.iters.map(String);
    const s = content(SEC[4], "STEP 3 · SEARCH", "The search converges fast: ~25 LLM edits", "Best program so far, scored on the 12 search networks (simulator)");
    simTag(s);
    s.addChart(pres.charts.LINE, [
      { name: "AdaEvolve (ours)", labels, values: o.curve },
      { name: "DT-FM GA + our simulator", labels, values: labels.map(() => D.train.ga_sim) },
    ], Object.assign({}, chartFrame, {
      x: X0, y: 2.0, w: 7.6, h: 4.45, chartColors: [HEX.orange, HEX.blue],
      lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7, valAxisMinVal: 1.2, valAxisMaxVal: 1.26, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00",
      showLegend: true, legendPos: "b", legendFontSize: 13, legendColor: HEX.ink, showValAxisTitle: true, valAxisTitle: "× faster than DT-FM", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted, showCatAxisTitle: true, catAxisTitle: "LLM edits (iterations)", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.muted,
    }));
    card(s, 8.85, 2.0, XR - 8.85, 2.05, { label: "SATURATION", head: `${o.within_0_5} edits`, body: "to come within 0.5% of the final score; the best program is edit " + o.best_iter });
    card(s, 8.85, 4.25, XR - 8.85, 2.2, { label: "SEARCH TIME", head: `${(o.wall_min / 60).toFixed(1)} h`, body: "100 LLM edits, each scored by the simulator on 12 networks", accent: true });
  }
  // algorithm
  {
    const steps = [["A cheap score that learns", "network-only estimate of the simulator, refitted to every simulator call"], ["Structured starts", "greedy grids, spectral embedding, region clusters: no simulator calls"], ["Exact sub-problems", "per stage: best gradient-chain order and best GPU-to-slot assignment"], ["Checked hill climbing", "the cheap score proposes moves; the simulator decides which to keep"]];
    const s = content(SEC[4], "STEP 3 · SEARCH", "What the LLM wrote: its own stand-in for the simulator", `AdaEvolve’s best program (${o.lines.toLocaleString("en-US")} lines, LLM edit ${o.best_iter}) · chain order: Held-Karp; assignment: Hungarian and min-max matching`);
    const w = 2.6, gap = (CW - 4 * w) / 3, y = 2.2, h = 2.8;
    steps.forEach(([head, body], i) => {
      const x = X0 + i * (w + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: i === 0 ? COL.tintBlue : COL.white }, line: { color: i === 0 ? COL.blue : COL.border, width: 1 } });
      numDot(s, x + 0.25, y + 0.25, i + 1, 0.42);
      tb(s, head, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 0.75, fontSize: 20, bold: true, color: COL.navy });
      tb(s, body, { x: x + 0.25, y: y + 1.6, w: w - 0.5, h: 1.1, fontSize: 16 });
      if (i < 3) arrow(s, x + w + 0.05, y + h / 2, x + w + gap - 0.05, y + h / 2, COL.muted, 2.5);
    });
    takeaway(s, 5.45, [t("With only 2,000 simulator calls, the program searches on a "), b("cheap learned score", COL.blue), t(" and spends the calls on checking")], 0.9);
  }
} else {
  const an = R.anneal;
  // method
  {
    const s = content(SEC[4], "STEP 3 · SEARCH", "Simulated annealing, scored by the simulator itself", "Placement = replicas × stages grid · 12 screening runs, the 3 best refined · temperature falls from 1–3% to 0.005% of the iteration time · GPUs with identical links are never swapped");
    const cx = X0 + 3.25, top = 2.15;
    box(s, cx - 1.45, top, 2.9, 0.95, "Current placement", { fill: COL.navy, color: COL.white, size: 16 });
    box(s, cx + 0.5, top + 2.05, 2.75, 0.95, "Simulator\npredicts s / iteration", { fill: COL.tintBlue, size: 16 });
    box(s, cx - 3.25, top + 2.05, 2.75, 0.95, "Accept if faster,\nsometimes if slower", { fill: COL.tintBlue, size: 16 });
    arrow(s, cx + 1.45, top + 0.5, cx + 1.9, top + 2.0, COL.blue, 2.5);
    tb(s, "random move", { x: cx + 1.85, y: top + 0.75, w: 1.8, h: 0.3, fontSize: 15, color: COL.blue, bold: true });
    arrow(s, cx + 0.45, top + 2.52, cx - 0.45, top + 2.52, COL.blue, 2.5);
    tb(s, "time", { x: cx - 0.5, y: top + 2.1, w: 1.0, h: 0.3, fontSize: 15, color: COL.blue, bold: true, align: "center" });
    arrow(s, cx - 1.9, top + 2.0, cx - 1.45, top + 0.5, COL.blue, 2.5);
    tb(s, "keep / undo", { x: cx - 3.6, y: top + 0.75, w: 1.7, h: 0.3, fontSize: 15, color: COL.blue, bold: true, align: "right" });
    tb(s, `repeated ${an.calls_mean_m} million times per network`, { x: X0, y: top + 3.35, w: 6.5, h: 0.35, fontSize: 18, bold: true, color: COL.orange, align: "center" });
    card(s, 8.1, 2.0, XR - 8.1, 1.42, { label: "MOVES", body: "Swap GPUs or replicas, cross or rotate pipelines" });
    card(s, 8.1, 3.54, XR - 8.1, 1.42, { label: "SCHEDULE", body: "Many short runs, the best refined, then a full swap search" });
    card(s, 8.1, 5.08, XR - 8.1, 1.38, { label: "BUDGET", body: `${an.calls_mean_m} M simulator calls per network, about ${Math.round(an.wall_mean_s / 60)} min on one core`, accent: true });
  }
  // search networks
  if (an.train) {
    const s = content(SEC[4], "STEP 3 · SEARCH", `Annealing on the simulator is ${an.train.toFixed(2)}× faster than DT-FM`, "× faster than DT-FM’s placement, the 12 networks of 8–64 GPUs used to develop the search (simulator); other searchers: 2,000 simulator calls");
    simTag(s); trainBars(s, an.train);
    card(s, 8.7, 2.0, XR - 8.7, 2.05, { label: "VS ORIGINAL DT-FM", head: `${an.train.toFixed(2)}× · ${an.heldout.toFixed(2)}× held-out`, body: "these 12 networks · 12 held-out networks of the same sizes", accent: true });
    card(s, 8.7, 4.25, XR - 8.7, 2.2, { label: "WHERE IT COMES FROM", head: `${D.train.ga_sim.toFixed(2)}× + ${((an.train / D.train.ga_sim - 1) * 100).toFixed(1)}%`, body: "our simulator in place of the cost model (same GA), then a longer, structured search" });
  }
  // more search, better placements
  if (an.scale) {
    const fmt = (c) => (c >= 1e6 ? `${(c / 1e6).toFixed(1)} M` : `${Math.round(c / 1000)} k`);
    const labels = an.scale.map((p) => fmt(p.calls));
    const s = content(SEC[4], "STEP 3 · SEARCH", "A cheap simulator lets us search a million placements", `× faster than DT-FM, ${R.wide.n} unseen networks (simulator) · the same annealing with every phase shortened in proportion · calls: average per network`);
    simTag(s);
    s.addChart(pres.charts.LINE, [
      { name: "Annealing on the simulator", labels, values: an.scale.map((p) => p.score) },
      { name: "DT-FM GA + our simulator (2,000 calls)", labels, values: labels.map(() => R.wide.ga_sim.all) },
    ], Object.assign({}, chartFrame, {
      x: X0, y: 2.0, w: 7.6, h: 4.45, chartColors: [HEX.orange, HEX.blue], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8,
      valAxisMinVal: 1.1, valAxisMaxVal: 1.32, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", showValue: false,
      showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, showValAxisTitle: true, valAxisTitle: "× faster than DT-FM", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted, showCatAxisTitle: true, catAxisTitle: "simulator calls per network", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.muted,
    }));
    card(s, 8.85, 2.0, XR - 8.85, 1.42, { label: "ONE SIMULATOR CALL", head: "0.15–1 ms", body: "one real run: about 8 min" });
    card(s, 8.85, 3.54, XR - 8.85, 1.42, { label: `${an.calls_mean_m} M PLACEMENTS`, head: `${Math.round(an.wall_mean_s / 60)} min vs ~20 years`, body: "simulator vs the real testbed", accent: true });
    card(s, 8.85, 5.08, XR - 8.85, 1.38, { label: "MORE SEARCH PAYS", head: `${an.scale[0].score.toFixed(2)}× → ${an.scale[an.scale.length - 1].score.toFixed(2)}×`, body: `from ${labels[0]} to ${labels[labels.length - 1]} calls` });
  }
  // algorithm
  {
    const steps = [["Group equal GPUs", "swaps of GPUs with identical links are skipped"], ["Screen many starts", "short annealing runs from region-ordered and greedy-chain starts"], ["Refine the best", "the best distinct results are annealed again, longer and cooler"], ["Finish with swaps", "every GPU swap is tried until none improves"]];
    const s = content(SEC[4], "STEP 3 · SEARCH", "The annealing schedule: screen wide, refine the best", "Every candidate in every step is scored by the simulator");
    const w = 2.6, gap = (CW - 4 * w) / 3, y = 2.2, h = 2.8;
    steps.forEach(([head, body], i) => {
      const x = X0 + i * (w + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: i === 1 ? COL.tintBlue : COL.white }, line: { color: i === 1 ? COL.blue : COL.border, width: 1 } });
      numDot(s, x + 0.25, y + 0.25, i + 1, 0.42);
      tb(s, head, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 0.75, fontSize: 20, bold: true, color: COL.navy });
      tb(s, body, { x: x + 0.25, y: y + 1.6, w: w - 0.5, h: 1.1, fontSize: 16 });
      if (i < 3) arrow(s, x + w + 0.05, y + h / 2, x + w + gap - 0.05, y + h / 2, COL.muted, 2.5);
    });
    takeaway(s, 5.45, [t("No learned model and no LLM in the loop: the search is plain, and the "), b("simulator’s speed", COL.blue), t(" pays for its length")], 0.9);
  }
}

// Results: measured first (real GPUs, 8 GPUs only), then the simulator for sizes we could not measure.
// chart helpers shared by both results sections
const W = R.wide, WO = W[OURS.key];
const three = (labels, ga, ours) => [
  { name: "DT-FM (original)", labels, values: labels.map(() => 1.0) },
  { name: "DT-FM GA + our simulator", labels, values: ga },
  { name: OURS.label, labels, values: ours },
];
const threeColors = [HEX.navy, HEX.blue, HEX.orange];
const colChart = (o) => Object.assign({}, chartFrame, {
  barDir: "col", barGrouping: "clustered", chartColors: threeColors, valAxisLabelFormatCode: "0.0", showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 13,
  showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 55,
  showValAxisTitle: true, valAxisTitle: "× faster than DT-FM", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
}, o);
const pct = (a, c) => `${((a / c - 1) * 100).toFixed(1)}%`;
// ---------- Results on real GPUs ----------
pres.addSection({ title: SEC[5] });
const M = R.a100m, MO = M[OURS.key];
const nA = M.cfg.filter((c) => c === "4x2").length, nB = M.cfg.length - nA;
// headline
{
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", `Real training: ${MO.geo_4x2.toFixed(2)}× and ${MO.geo_2x4.toFixed(2)}× faster than DT-FM`, `Measured seconds per iteration, real DT-FM training on 8 A100 GPUs with emulated links · ${M.cfg.length} networks · run-to-run noise about ±1%`);
  measTag(s);
  const labels = [`PP 4 × DP 2 (${nA} networks)`, `PP 2 × DP 4 (${nB} networks)`];
  s.addChart(pres.charts.BAR, three(labels, [M.ga_sim.geo_4x2, M.ga_sim.geo_2x4], [MO.geo_4x2, MO.geo_2x4]), colChart({ x: X0, y: 2.0, w: 6.9, h: 4.5, valAxisMinVal: 0.8, valAxisMaxVal: 1.3, valAxisMajorUnit: 0.1, dataLabelFormatCode: "0.000", dataLabelFontSize: 14 }));
  card(s, 8.1, 2.0, XR - 8.1, 1.6, { label: `GA + SIMULATOR → ${OURS.short.toUpperCase()}`, body: [t("PP 4 × DP 2:  "), { text: `${M.ga_sim.geo_4x2.toFixed(2)}× → ${MO.geo_4x2.toFixed(2)}×`, options: { bold: true, color: COL.navy, breakLine: true } }, t("PP 2 × DP 4:  "), b(`${M.ga_sim.geo_2x4.toFixed(2)}× → ${MO.geo_2x4.toFixed(2)}×`, COL.navy)], accent: true });
  card(s, 8.1, 3.75, XR - 8.1, 2.75, { label: "LIMIT: ONLY 8 GPUS", labelColor: COL.orange, body: [t("Only 40,320 placements exist, so the best is easy to reach: "), b(`${OURS.short} finds the simulator’s best on ${MO.at_sim_best} of ${M.cfg.length}`), t(`, the GA on ${M.ga_sim.at_sim_best} (within 2% on ${M.ga_sim.within_2pct}). Search methods separate only at larger sizes.`)] });
}
// network by network
{
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", "Network by network: gains where DT-FM picked badly", `Measured speedup over DT-FM’s placement on each network · A1–A${nA}: PP 4 × DP 2, B1–B${nB}: PP 2 × DP 4 · A1–A3 were used in the search`);
  measTag(s);
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM GA + our simulator", labels: M.labels, values: M.ga_sim.meas },
    { name: OURS.label, labels: M.labels, values: MO.meas },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.9, h: 4.5, barDir: "col", barGrouping: "clustered", chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0.8, valAxisMaxVal: 1.6, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", showValue: false,
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 40, catAxisLabelFontSize: 13,
    showValAxisTitle: true, valAxisTitle: "× faster than DT-FM (measured)", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
  }));
  const near = M.dtfm_vs_best_pct.filter((x) => x < 2).length;
  card(s, 9.05, 2.0, XR - 9.05, 1.42, { label: "RANGE", head: `${Math.min(...MO.meas).toFixed(2)}× – ${Math.max(...MO.meas).toFixed(2)}×`, body: `${OURS.short}, ${M.cfg.length} networks` });
  card(s, 9.05, 3.54, XR - 9.05, 1.42, { label: "NO GAIN POSSIBLE", head: `${near} networks`, body: "DT-FM within 2% of the best" });
  card(s, 9.05, 5.08, XR - 9.05, 1.42, { label: "PP 2 × DP 4", head: `${M.ga_sim.geo_2x4.toFixed(2)}× → ${MO.geo_2x4.toFixed(2)}×`, body: "where the GA falls short", accent: true });
}
// predicted vs measured
{
  const r = M.runs;
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", "The simulator predicted these runs in advance", `${r.n} training runs measured after the simulator was fitted, none used in the fit · each point: one run · first simulator: only the slowest links set the time`);
  measTag(s);
  const lo = 30, hi = 150, cx0 = X0, cy0 = 2.0, cw = 6.9, ch = 4.5, L = { x: 0.13, y: 0.05, w: 0.83, h: 0.74 };
  s.addChart(pres.charts.SCATTER, [
    { name: "measured", values: r.meas }, { name: "Our first simulator", values: r.first }, { name: "Our final simulator", values: r.final },
  ], Object.assign({}, chartFrame, {
    x: cx0, y: cy0, w: cw, h: ch, chartColors: [HEX.gray, HEX.blue], lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 6, layout: L,
    valAxisMinVal: lo, valAxisMaxVal: hi, valAxisMajorUnit: 30, catAxisMinVal: lo, catAxisMaxVal: hi, catAxisMajorUnit: 30, valAxisLabelFormatCode: "0", catAxisLabelFormatCode: "0", catAxisLabelFontSize: 13,
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, showValAxisTitle: true, valAxisTitle: "predicted s / iteration", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
    showCatAxisTitle: true, catAxisTitle: "measured s / iteration", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.muted,
  }));
  line(s, cx0 + L.x * cw, cy0 + (L.y + L.h) * ch, cx0 + (L.x + L.w) * cw, cy0 + L.y * ch, COL.navy, 1.25, "dash");
  card(s, 8.1, 2.0, XR - 8.1, 1.42, { label: "TIME ERROR, FINAL SIMULATOR", head: `${r.mape_final}%`, body: `mean over ${r.n} runs (max ${r.max_final}%)`, accent: true });
  card(s, 8.1, 3.54, XR - 8.1, 1.42, { label: "FIRST SIMULATOR", head: `${r.mape_first}%`, body: `max ${r.max_first}%` });
  card(s, 8.1, 5.08, XR - 8.1, 1.42, { label: "PREDICTED SPEEDUP", head: `${MO.pred_4x2.toFixed(2)}× · ${MO.pred_2x4.toFixed(2)}×`, body: `measured ${MO.geo_4x2.toFixed(2)}× · ${MO.geo_2x4.toFixed(2)}×` });
}
// simulator quality, measured
{
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", "A better simulator gives better real placements", `Measured speedup over DT-FM’s placement · the same DT-FM GA searching on our first and on our final simulator · ${nA} + ${nB} networks`);
  measTag(s);
  const labels = [`PP 4 × DP 2 (${nA} networks)`, `PP 2 × DP 4 (${nB} networks)`];
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM (original)", labels, values: [1, 1] },
    { name: "DT-FM GA + our first simulator", labels, values: [M.ga_first.geo_4x2, M.ga_first.geo_2x4] },
    { name: "DT-FM GA + our final simulator", labels, values: [M.ga_sim.geo_4x2, M.ga_sim.geo_2x4] },
    { name: OURS.label, labels, values: [MO.geo_4x2, MO.geo_2x4] },
  ], colChart({ x: X0, y: 2.0, w: 6.9, h: 4.5, chartColors: [HEX.navy, HEX.gray, HEX.blue, HEX.orange], valAxisMinVal: 0.8, valAxisMaxVal: 1.3, valAxisMajorUnit: 0.1, dataLabelFormatCode: "0.000", dataLabelFontSize: 12, legendFontSize: 12, barGapWidthPct: 45 }));
  card(s, 8.1, 2.0, XR - 8.1, 2.05, { label: "PP 2 × DP 4", head: `${M.ga_first.geo_2x4.toFixed(2)}× → ${M.ga_sim.geo_2x4.toFixed(2)}×`, body: "same search, only the simulator changed", accent: true });
  card(s, 8.1, 4.2, XR - 8.1, 2.3, { label: "PP 4 × DP 2", head: `${M.ga_first.geo_4x2.toFixed(2)}× = ${M.ga_sim.geo_4x2.toFixed(2)}×`, body: "both simulators lead the GA to the same placement on 9 of 10 networks" });
}
// qualitative example on one measured network (N8_s100 = A4)
{
  const region = [1, 2, 1, 1, 3, 2, 3, 4];
  const RD = { "1,1": 3.5, "2,2": 1.6, "3,3": 3.2, "4,4": 4.6, "1,2": 58.0, "1,3": 21.7, "1,4": 40.1, "2,3": 74.5, "2,4": 52.8, "3,4": 21.7 };
  const delay = (p, q) => { const a = Math.min(region[p], region[q]), c = Math.max(region[p], region[q]); return RD[`${a},${c}`]; };
  const i100 = M.nets.indexOf("N8_s100");
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", "Why it is faster: one network, two placements", `Network ${M.labels[i100]} (8 GPUs in 4 regions R1–R4) · link delay in ms, orange ≥ 50 ms · measured s / iteration`);
  measTag(s);
  const worst = {};
  const panel = (x0, name, secs, rankMap, main) => {
    const pod = {}; rankMap.forEach((r, p) => { pod[`${r % 4},${Math.floor(r / 4)}`] = p; });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0, y: 1.95, w: 5.55, h: 3.95, rectRadius: 0.08, fill: { color: main ? COL.tintBlue : COL.white }, line: { color: main ? COL.blue : COL.border, width: 1 } });
    tb(s, [b(name, main ? COL.orange : COL.navy), t(`   ${secs} s / iteration`)], { x: x0 + 0.25, y: 2.1, w: 5.0, h: 0.4, fontSize: 20 });
    const gx = x0 + 0.45, gy = 3.0, bw = 0.72, bh = 0.5, dx = 1.38, dy = 1.45;
    let maxPP = 0, maxDP = 0, sumPP = 0;
    for (let st = 0; st < 4; st++) tb(s, `stage ${st}`, { x: gx + st * dx - 0.2, y: 2.6, w: bw + 0.4, h: 0.28, fontSize: 13, color: COL.muted, align: "center" });
    for (let r = 0; r < 2; r++) for (let st = 0; st < 3; st++) {
      const d = delay(pod[`${st},${r}`], pod[`${st + 1},${r}`]); maxPP = Math.max(maxPP, d); sumPP += d; const slow = d >= 50;
      const yy = gy + r * dy + bh / 2;
      line(s, gx + st * dx + bw, yy, gx + (st + 1) * dx, yy, slow ? COL.orange : GRAY, slow ? 5 : 2);
      tb(s, String(Math.round(d)), { x: gx + st * dx + bw, y: r === 0 ? yy - 0.33 : yy + 0.05, w: dx - bw, h: 0.28, fontSize: 14, bold: slow, color: slow ? COL.orange : COL.muted, align: "center" });
    }
    for (let st = 0; st < 4; st++) {
      const d = delay(pod[`${st},0`], pod[`${st},1`]); maxDP = Math.max(maxDP, d); const slow = d >= 50;
      const xx = gx + st * dx + bw / 2;
      line(s, xx, gy + bh, xx, gy + dy, slow ? COL.orange : GRAY, slow ? 5 : 2, slow ? undefined : "dash");
      tb(s, String(Math.round(d)), { x: xx + 0.06, y: gy + bh + (dy - bh) / 2 - 0.14, w: 0.5, h: 0.28, fontSize: 14, bold: slow, color: slow ? COL.orange : COL.muted });
    }
    for (let r = 0; r < 2; r++) for (let st = 0; st < 4; st++) box(s, gx + st * dx, gy + r * dy, bw, bh, `R${region[pod[`${st},${r}`]]}`, { fill: COL.white, lineColor: COL.navy, size: 14 });
    tb(s, [t("slowest link: pipeline "), b(`${Math.round(maxPP)} ms`, maxPP >= 50 ? COL.orange : COL.navy), t(" · gradient "), b(`${Math.round(maxDP)} ms`, maxDP >= 50 ? COL.orange : COL.navy)],
      { x: x0 + 0.25, y: 5.4, w: 5.1, h: 0.35, fontSize: 15 });
    worst[main ? "ours" : "dtfm"] = { pp: Math.round(maxPP), dp: Math.round(maxDP), sum: Math.round(sumPP) };
  };
  panel(X0, "DT-FM", M.dtfm_s[i100], M.rank_maps_s100.dtfm, false);
  panel(XR - 5.55, OURS.short, MO.s[i100], M.rank_maps_s100[OURS.key === "ours" ? "ds_struct" : "anneal_direct"], true);
  tb(s, [t(`DT-FM’s slowest links: ${worst.dtfm.pp} ms in a pipeline, ${worst.dtfm.dp} ms for gradients. ${OURS.short}: `), b(`${worst.ours.pp} ms and ${worst.ours.dp} ms`, COL.blue), t(": a shorter pipeline period and a shorter gradient sync")],
    { x: X0, y: 6.0, w: CW, h: 0.7, fontSize: 18, color: COL.navy });
}
// a case the final simulator fixed
{
  const h = D.slow_hops;
  const slower = (ratio) => Math.round((1 / ratio - 1) * 100); // ratio = DT-FM time / lower placement time
  const s = content(SEC[5], "RESULTS · MEASURED ON REAL GPUS", "Real GPUs taught us: slow hops add up", "One measured 8-GPU network · first simulator: only the slowest links set the time · error: on networks left out of the fit");
  measTag(s);
  const rows = [
    { name: "DT-FM placement", y: 2.75, slow: [[2, "39 ms"]], hops: 1 },
    { name: "Placement with four slow hops", y: 5.0, slow: [[0, "30 ms"]], hops: 4, second: [[0, "39 ms"], [1, "39 ms"], [2, "30 ms"]] },
  ];
  const x0 = 1.25, dx = 1.55, d = 0.5;
  rows.forEach((r) => {
    tb(s, r.name, { x: X0, y: r.y - 0.72, w: 7, h: 0.38, fontSize: 18, bold: true, color: COL.navy });
    [0, 1].forEach((k) => {
      const yy = r.y + 0.1 + k * 0.75;
      const slow = k === 0 ? r.slow : (r.second || []);
      for (let i = 0; i < 3; i++) {
        const sl = slow.find(([j]) => j === i);
        line(s, x0 + i * dx + d, yy + d / 2, x0 + (i + 1) * dx, yy + d / 2, sl ? COL.orange : GRAY, sl ? 7 : 2.5);
        if (sl) tb(s, sl[1], { x: x0 + i * dx + d, y: yy - 0.33, w: dx - d, h: 0.3, fontSize: 14, bold: true, color: COL.orange, align: "center" });
      }
      for (let i = 0; i < 4; i++) s.addShape(pres.shapes.OVAL, { x: x0 + i * dx, y: yy, w: d, h: d, fill: { color: COL.white }, line: { color: COL.navy, width: 2 } });
    });
    tb(s, [t("slow hops "), b(String(r.hops), r.hops > 1 ? COL.orange : COL.navy)], { x: x0 + 3 * dx + d + 0.3, y: r.y + 0.48, w: 1.6, h: 0.4, fontSize: 18 });
  });
  const cx = 8.45, cw = XR - cx, ch = 1.02, cg = 0.13;
  const cards = [
    { label: "OUR FIRST SIMULATOR", body: [t("Lower placement "), b(`${Math.round((h.ratio_v2 - 1) * 100)}% faster`)] },
    { label: "MEASURED", body: [t("Lower placement "), b(`${slower(h.ratio_measured)}% slower`, COL.orange)] },
    { label: "OUR FINAL SIMULATOR", body: [t("Lower placement "), b(`${slower(h.ratio_v32)}% slower`, COL.blue)], accent: true },
    { label: "TIME ERROR, ALL RUNS", body: [t("first "), b(`${D.validation_v2_vs_v3.v2.loto_mape_all}%`), t(" → final "), b(`${D.validation_v2_vs_v3["v3.2"].loto_mape_all}%`, COL.blue)] },
  ];
  cards.forEach((c, i) => card(s, cx, 2.0 + i * (ch + cg), cw, ch, c));
}

// ---------- Results on the simulator: DT-FM (original) vs DT-FM GA + our simulator vs ours ----------
pres.addSection({ title: SEC[6] });
// by size
{
  const s = content(SEC[6], "RESULTS · BEYOND 8 GPUS · SIMULATOR", `Beyond 8 GPUs: ${WO.all.toFixed(2)}× faster on ${W.n} unseen networks`, `Scored by our simulator, not measured · ${W.n} generated networks of 8–128 GPUs in ${W.shapes_n} (size, PP × DP) shapes, none used in the search · geomean speedup`);
  simTag(s);
  const labels = [`All ${W.n}`].concat(W.band_labels.map((l, i) => `${l} (${W.band_n[i]})`));
  s.addChart(pres.charts.BAR, three(labels, [W.ga_sim.all].concat(W.ga_sim.bands), [WO.all].concat(WO.bands)), colChart({ x: X0, y: 2.0, w: 7.7, h: 4.5, valAxisMinVal: 0.8, valAxisMaxVal: 1.5, valAxisMajorUnit: 0.1 }));
  card(s, 8.95, 2.0, XR - 8.95, 1.42, { label: "SIMULATOR ALONE", head: `${W.ga_sim.all.toFixed(2)}×`, body: "DT-FM’s GA on our simulator" });
  card(s, 8.95, 3.54, XR - 8.95, 1.42, { label: "PLUS OUR SEARCH", head: `${WO.all.toFixed(2)}×`, body: `+${pct(WO.all, W.ga_sim.all)} over the GA`, accent: true });
  card(s, 8.95, 5.08, XR - 8.95, 1.42, { label: "72–128 GPUS", head: `${WO.bands[2].toFixed(2)}×`, body: `+${pct(WO.bands[2], W.ga_sim.bands[2])} over the GA` });
}
// network by network
{
  const v = WO.vs_ga;
  const s = content(SEC[6], "RESULTS · SIMULATOR", `Network by network: never slower, up to ${WO.max.toFixed(1)}× faster`, `Scored by our simulator, not measured · the same ${W.n} networks · number of networks in each speedup range`);
  simTag(s);
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM GA + our simulator", labels: W.hist_labels, values: W.ga_sim.hist },
    { name: OURS.label, labels: W.hist_labels, values: WO.hist },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.7, h: 4.5, barDir: "col", barGrouping: "clustered", chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 35, valAxisMajorUnit: 5, showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd",
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 55, showValAxisTitle: true, valAxisTitle: "networks", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
    showCatAxisTitle: true, catAxisTitle: "speedup over DT-FM (original)", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.muted,
  }));
  card(s, 8.95, 2.0, XR - 8.95, 1.42, { label: "RANGE", head: `${WO.min.toFixed(2)}× – ${WO.max.toFixed(2)}×`, body: `median ${WO.median.toFixed(2)}× (GA: ${W.ga_sim.median.toFixed(2)}×)` });
  card(s, 8.95, 3.54, XR - 8.95, 1.42, { label: "≥ 1.5× FASTER", head: `${WO.ge_1_5} networks`, body: `GA + simulator: ${W.ga_sim.ge_1_5}`, accent: true });
  card(s, 8.95, 5.08, XR - 8.95, 1.42, { label: "VS GA + SIMULATOR", head: `${v.wins} better · ${v.losses} worse`, body: `${v.ties} equal; ${String(v.worst_pct).replace("-", "−")}% to +${v.best_pct}%` });
}
// by shape
{
  const s = content(SEC[6], "RESULTS · SIMULATOR", "Every parallelism shape gains, also unseen ones", `Scored by our simulator, not measured · the same ${W.n} networks grouped by PP × DP shape · new shapes: (size, PP × DP) not among the search networks`);
  simTag(s);
  const labels = W.shape_labels.map((l, i) => `${l} (${W.shape_n[i]})`).concat([`Shapes in the search (${W.n - W.unseen_n})`, `New shapes (${W.unseen_n})`]);
  s.addChart(pres.charts.BAR, three(labels, W.ga_sim.shapes.concat([W.ga_sim.seen, W.ga_sim.unseen]), WO.shapes.concat([WO.seen, WO.unseen])), colChart({ x: X0, y: 2.0, w: 7.7, h: 4.5, valAxisMinVal: 0.8, valAxisMaxVal: 1.5, valAxisMajorUnit: 0.1, catAxisLabelFontSize: 12 }));
  const best = WO.shapes.indexOf(Math.max(...WO.shapes));
  card(s, 8.95, 2.0, XR - 8.95, 1.42, { label: "EVERY SHAPE", head: `${Math.min(...WO.shapes).toFixed(2)}× – ${Math.max(...WO.shapes).toFixed(2)}×`, body: "faster than DT-FM" });
  card(s, 8.95, 3.54, XR - 8.95, 1.42, { label: "LARGEST GAIN", head: `${WO.shapes[best].toFixed(2)}×`, body: ["more stages than replicas", "square shapes", "more replicas than stages"][best], accent: true });
  card(s, 8.95, 5.08, XR - 8.95, 1.42, { label: "NEW SHAPES", head: `${WO.unseen.toFixed(2)}×`, body: `GA + simulator: ${W.ga_sim.unseen.toFixed(2)}×` });
}
// 20 more networks: how close to the best known
if (R.new20.complete) {
  const g = R.new20, o = g[OURS.key];
  const off = o.map((x, i) => (g.best[i] / x - 1) * 100), offGa = g.ga_sim.map((x, i) => (g.best[i] / x - 1) * 100);
  const s = content(SEC[6], "RESULTS · SIMULATOR", "How much is left? Ours vs the best known placement", "Scored by our simulator, not measured · 20 more networks (5 per size) · best known: fastest found by any method we ran, incl. a 400,000-call search; not a proven optimum");
  simTag(s);
  const labels = g.sizes.map((n) => `${n} GPUs`);
  const series = three(labels, g.ga_sim, o).concat([{ name: "Best known", labels, values: g.best }]);
  s.addChart(pres.charts.BAR, series, colChart({ x: X0, y: 2.0, w: 7.7, h: 4.5, chartColors: threeColors.concat([HEX.gray]), valAxisMinVal: 0.8, valAxisMaxVal: 1.6, valAxisMajorUnit: 0.2, dataLabelFontSize: 12, barGapWidthPct: 45 }));
  card(s, 8.95, 2.0, XR - 8.95, 2.05, { label: OURS.short.toUpperCase(), head: Math.max(...off) < 0.05 ? "the best known" : `≤ ${Math.max(...off).toFixed(1)}% off`, body: VARIANT === "anneal" ? `it is the best known on ${g.anneal_best_on} of 20 networks` : "the best known, at every size", accent: true });
  card(s, 8.95, 4.25, XR - 8.95, 2.2, { label: "DT-FM GA + SIMULATOR", head: `up to ${Math.max(...offGa).toFixed(1)}% off`, body: `original DT-FM: up to ${Math.round((Math.max(...g.best) - 1) * 100)}%` });
}
// time to produce a placement
if (R.new20.complete) {
  const g = R.new20, tm = g.time, o = tm[OURS.key];
  const s = content(SEC[6], "RESULTS · SIMULATOR", VARIANT === "anneal" ? "Search time: 4–8 minutes at every size" : "And it is fast: seconds, where the GA takes minutes", "Wall-clock seconds to produce one placement, mean of 5 networks per size, one CPU core each (log scale)");
  const labels = g.sizes.map((n) => `${n} GPUs`);
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM (original)", labels, values: tm.dtfm }, { name: "DT-FM GA + our simulator", labels, values: tm.ga_sim }, { name: OURS.label, labels, values: o },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.7, h: 4.5, barDir: "col", barGrouping: "clustered", chartColors: threeColors, valAxisLogScaleBase: 10, valAxisMinVal: 0.1, valAxisMaxVal: 10000, valAxisLabelFormatCode: "#,##0.#",
    showValue: true, dataLabelFormatCode: "#,##0", dataLabelPosition: "outEnd", dataLabelFontSize: 12, showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 55,
    showValAxisTitle: true, valAxisTitle: "seconds per placement", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
  }));
  const k = g.sizes.length - 1;
  card(s, 8.95, 2.0, XR - 8.95, 2.05, { label: "128 GPUS", head: `${Math.round(o[k])} s vs ${Math.round(tm.dtfm[k] / 60)} min`, body: `${OURS.short} vs the original DT-FM search`, accent: true });
  card(s, 8.95, 4.25, XR - 8.95, 2.2, VARIANT === "anneal"
    ? { label: "WHY IT IS AFFORDABLE", head: "simulator calls", body: "a candidate costs under 1 ms: a million fit in minutes" }
    : { label: "WHY", head: "2,000 calls", body: "cheap rules propose; the simulator only checks" });
}

// ---------- Summary ----------
pres.addSection({ title: SEC[7] });
{
  const s = content(SEC[7], "SUMMARY", "Takeaways", null);
  const summary = [
    "Distance hurts more than bandwidth suggests: the TCP window caps far links, and DT-FM’s cost model misses it",
    `A simulator fitted to 120 real runs orders ${D.validation.pairs_pct}% of placement pairs right (cost model ${D.validation.cm_pairs_pct}%) and predicted ${M.runs.n} later runs within ${M.runs.mape_final}%`,
    `Real GPUs: ${MO.geo_4x2.toFixed(2)}× and ${MO.geo_2x4.toFixed(2)}× faster than DT-FM on ${M.cfg.length} networks (GA + simulator ${M.ga_sim.geo_4x2.toFixed(2)}× and ${M.ga_sim.geo_2x4.toFixed(2)}×), as the simulator predicted`,
    VARIANT === "anneal"
      ? `Simulator: ${OURS.short.toLowerCase()} is ${WO.all.toFixed(2)}× faster than DT-FM on ${W.n} unseen networks (GA + simulator ${W.ga_sim.all.toFixed(2)}×), after ${R.anneal.calls_mean_m} M cheap simulator calls per network`
      : `Beyond 8 GPUs (simulator): the LLM-evolved algorithm is ${WO.all.toFixed(2)}× faster than DT-FM on ${W.n} unseen networks (GA + simulator ${W.ga_sim.all.toFixed(2)}×)`,
  ];
  summary.forEach((text, i) => {
    const y = 2.05 + i * 0.98;
    numDot(s, X0, y + 0.06, i + 1, 0.42);
    tb(s, text, { x: X0 + 0.7, y, w: CW - 0.7, h: 0.85, fontSize: 20, color: COL.navy });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0, y: 6.05, w: CW, h: 0.6, rectRadius: 0.06, fill: { color: COL.tint }, line: { color: COL.tint } });
  tb(s, "Limits: real-GPU checks only at 8 GPUs, where every good search ends near the best · larger sizes rest on the simulator · no proven optimum", { x: X0 + 0.25, y: 6.05, w: CW - 0.5, h: 0.6, fontSize: 16, color: INK, valign: "middle" });
}
{
  const s = pres.addSlide({ masterName: "END_DARK", sectionTitle: SEC[7] });
  s.addText("Thank you", { placeholder: "title" });
}

(async () => {
  const out = process.argv[2] || "deck.pptx";
  // speaker notes: Korean script for the final (AdaEvolve) deck, one entry per slide
  if (VARIANT === "adaevolve") require("./notes_ko.json").forEach((n, i) => pres.slides[i].addNotes(n));
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out, VARIANT);
})();
