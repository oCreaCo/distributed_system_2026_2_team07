// English project deck, simulator v2 only. Style follows the reference deck (Ray OSDI'18 presentation):
// 16:9, white content slides, dark navy title/end slides, blue section eyebrow, 32pt navy titles,
// rounded white cards with a light border, footer source line + page number. Font: IBM Plex Sans.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/yeomjy/.claude/skills/synced/89ab9add-361b-40f9-a0a9-c1af08534223_adb14c45-4748-46b1-81fd-d401cd2cd3fd/pptx/scripts/apply_theme.js");
const D = require("./data.json"); // all numbers shown in the deck (simulator v2), see data.json "_source"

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
pres.title = "Measure, Model, Evolve: GPU Placement for Geo-Distributed Training";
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
  if (body) tb(s, body, { x: x + 0.25, y: cy, w: w - 0.5, h: y + h - cy - 0.15, fontSize: 18, color: INK, paraSpaceAfter: 4 });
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
const SEC = ["Introduction", "Approach", "Measure", "Model", "Search", "Verify", "Summary"];

// ======================= slides =======================
// 1. Title
pres.addSection({ title: SEC[0] });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: SEC[0] });
  s.addText("DISTRIBUTED SYSTEMS 2026-2 · TEAM 07", { placeholder: "eyebrow" });
  s.addText("Measure, Model, Evolve:\nGPU Placement for Geo-Distributed Training", { placeholder: "title" });
  s.addText("Faster training across regions", { placeholder: "subtitle" });
}

// 2. Results at a glance
{
  const s = content(SEC[0], "RESULTS AT A GLANCE", "What we achieved", null);
  const stats = [
    [`${D.heldout.adaevolve.toFixed(2)}×`, "faster than DT-FM’s placement", "12 unseen networks of 8–64 GPUs (simulator)"],
    [`${D.a100.geo}×`, "faster real training than DT-FM", "8 A100 GPUs, networks not used in the search"],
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
  takeaway(s, 5.6, [t("How: "), b("measure", COL.blue), t(" real training → "), b("model", COL.blue), t(" it in a simulator → let an LLM "), b("search", COL.blue), t(" for a placement algorithm → "), b("verify", COL.blue)]);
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
    ["3", "Search", "an LLM evolves the placement program, scored by the simulator"],
    ["4", "Verify", "against the exact optimum, and again on real GPUs"],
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

// 9. C2 model
pres.addSection({ title: SEC[3] });
{
  const s = content(SEC[3], "STEP 2 · MODEL", "Iteration time is set by the two slowest links", "Parameters fitted to 120 measured runs");
  const gx = 1.45, gy = 2.5, bw = 0.95, bh = 0.6, dx = 1.45, dy = 1.75;
  for (let r = 0; r < 2; r++) {
    tb(s, `replica ${r}`, { x: X0 - 0.05, y: gy + r * dy - 0.42, w: 1.6, h: 0.3, fontSize: 15, bold: true, color: COL.muted });
    for (let st = 0; st < 4; st++) {
      box(s, gx + st * dx, gy + r * dy, bw, bh, "GPU", { fill: COL.white, lineColor: COL.navy, color: COL.navy, size: 14 });
      if (st < 3) { const slow = r === 1 && st === 1; line(s, gx + st * dx + bw, gy + r * dy + bh / 2, gx + (st + 1) * dx, gy + r * dy + bh / 2, slow ? COL.orange : GRAY, slow ? 6 : 2.5); }
    }
  }
  for (let st = 0; st < 4; st++) { const slow = st === 2; line(s, gx + st * dx + bw / 2, gy + bh, gx + st * dx + bw / 2, gy + dy, slow ? COL.blue : GRAY, slow ? 6 : 2.5, slow ? undefined : "dash"); }
  tb(s, "C", { x: gx + 1 * dx + bw + 0.05, y: gy + dy + bh / 2 + 0.05, w: 0.5, h: 0.45, fontSize: 26, bold: true, color: COL.orange });
  tb(s, "D", { x: gx + 2 * dx + bw / 2 + 0.12, y: gy + bh + 0.35, w: 0.5, h: 0.45, fontSize: 26, bold: true, color: COL.blue });
  tb(s, [b("C", COL.orange), t(" slowest pipeline link   "), b("D", COL.blue), t(" slowest gradient link")], { x: X0, y: 5.6, w: 6.6, h: 0.35, fontSize: 16 });
  card(s, 7.6, 2.0, XR - 7.6, 1.35, { label: "ONE LINK", body: "delay + size ÷ min(bandwidth, window ÷ RTT)" });
  card(s, 7.6, 3.5, XR - 7.6, 1.35, { label: "ONE ITERATION", body: [t("≈ f(C, D): grows with "), b("C"), t(" and "), b("D")] });
  card(s, 7.6, 5.0, XR - 7.6, 1.35, { label: "CALIBRATION", body: "10 parameters (compute, overlap, …) fitted to measurements" });
}

// 10. C2 validation
{
  const v = D.validation;
  const s = content(SEC[3], "STEP 2 · MODEL", `Simulator vs DT-FM’s cost model: ${v.pairs_pct}% vs ${v.cm_pairs_pct}%`, "Same 120 measured runs and pairs for both; the simulator predicts each network from a fit without it");
  tb(s, "Placement pairs ordered right (faster of two)", { x: X0, y: 2.0, w: 6.8, h: 0.34, fontSize: 16, bold: true, color: COL.muted });
  s.addChart(pres.charts.BAR, [
    { name: "pairs", labels: ["DT-FM cost model", "Our simulator"], values: [v.cm_pairs_pct, v.pairs_pct] },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.4, w: 6.6, h: 3.0, barDir: "bar", chartColors: [HEX.gray, HEX.blue],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"", showLegend: false, showValue: true, dataLabelFormatCode: "0\"%\"", dataLabelPosition: "outEnd", dataLabelFontSize: 18,
    barGapWidthPct: 50, catAxisOrientation: "maxMin",
  }));
  tb(s, [t("coin flip = 50% · cost model ties "), b(String(v.cm_tied_pairs)), t(` of ${v.pairs.split("/")[1].trim()} pairs`)], { x: X0, y: 5.55, w: 6.6, h: 0.35, fontSize: 15, color: COL.muted });
  card(s, 7.9, 2.0, XR - 7.9, 2.05, { label: "BEST PICK", head: `${v.top1_mean}% vs ${v.cm_top1_mean}%`, body: `slower than the fastest placement, ours vs cost model (max ${v.top1_max}% vs ${v.cm_top1_max}%)`, accent: true });
  card(s, 7.9, 4.25, XR - 7.9, 2.05, { label: "TIME ERROR", head: `${v.sim_err_lo}–${v.sim_err_hi}% vs ${v.cost_err_lo}–${v.cost_err_hi}%`, body: "our simulator vs DT-FM’s cost model, per network" });
}

// 11. C3 method
pres.addSection({ title: SEC[4] });
{
  const s = content(SEC[4], "STEP 3 · SEARCH", "The LLM edits a placement program, not a placement", "SkyDiscover search strategies EvoX and AdaEvolve · LLM: DeepSeek V4.1 Flash via OpenRouter");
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
  card(s, 8.1, 2.0, XR - 8.1, 1.15, { label: "PROGRAM", body: "Topology in, placement out" });
  card(s, 8.1, 3.3, XR - 8.1, 1.3, { label: "BUDGET", body: "2,000 simulator calls, 30 s per topology" });
  card(s, 8.1, 4.75, XR - 8.1, 1.65, { label: "SCORE", body: "Speedup over the DT-FM placement, geomean of 12 topologies", accent: true });
}

// 12. C3 baseline
{
  const r = D.train;
  const s = content(SEC[4], "STEP 3 · SEARCH", `The evolved program is ${r.adaevolve.toFixed(2)}× faster than DT-FM`, "× faster than DT-FM’s placement, 12 networks used in the search (simulator); same 2,000-call budget for every searcher");
  const labels = ["DT-FM (original)", "Random search", "Starting program", "DT-FM GA + our simulator", "EvoX", "AdaEvolve"];
  const vals = [1.0, r.random, r.seed, r.ga_sim, r.evox, r.adaevolve];
  s.addChart(pres.charts.BAR, [{ name: "score", labels, values: vals }], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.4, h: 4.45, barDir: "bar", chartColors: [HEX.navy, HEX.gray, HEX.gray, HEX.blue, HEX.gray, HEX.orange],
    valAxisMinVal: 0.9, valAxisMaxVal: 1.3, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", showLegend: false, barGapWidthPct: 45, catAxisOrientation: "maxMin",
  }));
  card(s, 8.7, 2.0, XR - 8.7, 2.05, { label: "VS ORIGINAL DT-FM", head: `${r.adaevolve.toFixed(2)}× · ${D.heldout.adaevolve.toFixed(2)}× unseen`, body: "AdaEvolve’s placements, simulated", accent: true });
  card(s, 8.7, 4.25, XR - 8.7, 2.2, { label: "WHERE IT COMES FROM", head: `${r.ga_sim.toFixed(2)}× + ${D.main_vs_ga_train_pct}%`, body: "our simulator in place of the cost model (same GA), then the evolved algorithm" });
}

// 13. C3 curve
{
  const cv = D.curve;
  const s = content(SEC[4], "STEP 3 · SEARCH", "The search is cheap: ~25 LLM edits, $2.68", "Best program at each checkpoint, scored on the 12 search networks after the search (final simulator parameters)");
  const labels = cv.iters.map(String);
  s.addChart(pres.charts.LINE, [
    { name: "EvoX", labels, values: cv.evox },
    { name: "AdaEvolve", labels, values: cv.adaevolve },
    { name: "DT-FM GA + simulator", labels, values: cv.iters.map(() => D.train.ga_sim) },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.6, h: 4.45, chartColors: [D.main === "EvoX" ? HEX.orange : HEX.blue, D.main === "AdaEvolve" ? HEX.orange : HEX.blue, HEX.navy],
    lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7, valAxisMinVal: cv.ymin, valAxisMaxVal: cv.ymax, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00",
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, showValAxisTitle: true, valAxisTitle: "× faster than DT-FM", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted, showCatAxisTitle: true, catAxisTitle: "LLM edits (iterations)", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.muted,
  }));
  card(s, 8.85, 2.0, XR - 8.85, 2.05, { label: "SATURATION", head: "~25 edits", body: "then at most 0.5% more in the next 75" });
  card(s, 8.85, 4.25, XR - 8.85, 2.2, { label: "COST (ADAEVOLVE)", head: "$2.68 · 73 min", body: "for 100 LLM edits", accent: true });
}

// 14. C3 algorithm
{
  const a = {
    steps: [["Link-time table", "TCP window included"], ["Group replicas", "nearby GPUs together"], ["Order stages", "minimize the slowest hop"], ["Screen, then check", "with the simulator, ≤ 2,000 calls"]],
    highlight: 2,
    takeaway: [t("Steps 2–3 keep DT-FM's skeleton; the objective changes from the "), b("sum"), t(" of link times to the "), b("slowest link", COL.blue)],
  };
  const s = content(SEC[4], "STEP 3 · SEARCH", "AdaEvolve's program: DT-FM's skeleton, new objective", "AdaEvolve's best program (1,091 lines): exact dynamic programming for small stage orders, an approximation for large ones");
  const w = 2.6, gap = (CW - 4 * w) / 3, y = 2.2, h = 2.55;
  a.steps.forEach(([head, body], i) => {
    const x = X0 + i * (w + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: i === a.highlight ? COL.tintBlue : COL.white }, line: { color: i === a.highlight ? COL.blue : COL.border, width: 1 } });
    numDot(s, x + 0.25, y + 0.25, i + 1, 0.42);
    tb(s, head, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 0.75, fontSize: 20, bold: true, color: COL.navy });
    tb(s, body, { x: x + 0.25, y: y + 1.6, w: w - 0.5, h: 0.85, fontSize: 16 });
    if (i < 3) arrow(s, x + w + 0.05, y + h / 2, x + w + gap - 0.05, y + h / 2, COL.muted, 2.5);
  });
  takeaway(s, 5.3, a.takeaway, 0.9);
}

// 15. C4 MILP
pres.addSection({ title: SEC[5] });
{
  const s = content(SEC[5], "STEP 4 · VERIFY", "Two bottlenecks make the exact optimum computable", "Exact solver: mixed-integer program (MILP) per (C, D) threshold; regions instead of GPUs scale it to N = 128");
  const ox = 1.5, oy = 6.0, pw = 5.6, ph = 3.7;
  // staircase (feasible region above-right)
  const st = [[0.0, 3.2], [1.0, 3.2], [1.0, 2.3], [2.1, 2.3], [2.1, 1.4], [3.5, 1.4], [3.5, 0.6], [5.3, 0.6]];
  s.addShape(pres.shapes.RECTANGLE, { x: ox + 0.35, y: oy - ph, w: pw - 0.35, h: ph - 0.6, fill: { color: "F6E6DA" }, line: { color: "F6E6DA" } });
  // mask infeasible (below staircase) with white steps
  [[0.35, 1.0, 3.2], [1.0, 2.1, 2.3], [2.1, 3.5, 1.4], [3.5, 5.6, 0.6]].forEach(([x1, x2, hgt]) => s.addShape(pres.shapes.RECTANGLE, { x: ox + x1, y: oy - hgt, w: x2 - x1, h: hgt, fill: { color: COL.white }, line: { color: COL.white } }));
  for (let i = 0; i < st.length - 1; i++) line(s, ox + 0.35 + st[i][0], oy - st[i][1], ox + 0.35 + st[i + 1][0], oy - st[i + 1][1], COL.orange, 4);
  arrow(s, ox, oy, ox + pw + 0.1, oy, COL.navy, 2); arrow(s, ox, oy, ox, oy - ph - 0.1, COL.navy, 2);
  tb(s, "C (pipeline bottleneck) allowed →", { x: ox + 1.2, y: oy + 0.08, w: 4.6, h: 0.32, fontSize: 15, color: COL.muted, align: "right" });
  tb(s, "D (gradient bottleneck) allowed →", { x: ox - 0.38 - ph / 2, y: oy - ph / 2 - 0.2, w: ph, h: 0.4, fontSize: 15, color: COL.muted, rotate: 270, align: "center" });
  tb(s, "a placement exists", { x: ox + 2.9, y: oy - ph + 0.25, w: 2.6, h: 0.36, fontSize: 18, bold: true, color: COL.orange });
  tb(s, "none", { x: ox + 0.7, y: oy - 1.0, w: 1.4, h: 0.36, fontSize: 18, bold: true, color: COL.muted });
  [[1.0, 3.2], [2.1, 2.3], [5.3, 0.6]].forEach(([x, y]) => s.addShape(pres.shapes.OVAL, { x: ox + 0.35 + x - 0.09, y: oy - y - 0.09, w: 0.18, h: 0.18, fill: { color: COL.navy }, line: { color: COL.navy } }));
  s.addShape(pres.shapes.OVAL, { x: ox + 0.35 + 3.5 - 0.15, y: oy - 1.4 - 0.15, w: 0.3, h: 0.3, fill: { color: COL.blue }, line: { color: COL.blue } });
  tb(s, "optimum", { x: ox + 0.35 + 3.62, y: oy - 1.95, w: 1.5, h: 0.36, fontSize: 18, bold: true, color: COL.blue });
  card(s, 7.75, 2.0, XR - 7.75, 1.35, { label: "DECIDE", body: "“Is there a placement within C and D?” → exact MILP" });
  card(s, 7.75, 3.5, XR - 7.75, 1.35, { label: "SEARCH", body: "Check only the corners of the staircase" });
  card(s, 7.75, 5.0, XR - 7.75, 1.35, { label: "RESULT", body: "Exact optimum per topology: a ruler for every method", accent: true });
}

// 16. C4 gap
{
  const g = D.gap;
  const s = content(SEC[5], "STEP 4 · VERIFY", `New networks: DT-FM up to ${Math.round(Math.max(...g.dtfm))}% off, AdaEvolve ≤ ${Math.round(Math.max(...g.adaevolve))}%`, "20 new networks (5 per size) never used in the search, including the larger N = 128; 2 of the 20 optima are solver upper bounds");
  const labels = ["N16", "N32", "N64", "N128"];
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM (original)", labels, values: g.dtfm },
    { name: "DT-FM GA + our simulator", labels, values: g.ga_sim },
    { name: "EvoX", labels, values: g.evox },
    { name: "AdaEvolve", labels, values: g.adaevolve },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 8.0, h: 4.45, barDir: "col", barGrouping: "clustered", chartColors: [HEX.navy, HEX.blue, HEX.gray, HEX.orange],
    valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, valAxisLabelFormatCode: "0\"%\"", showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd", dataLabelFontSize: 12,
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 50,
    showValAxisTitle: true, valAxisTitle: "slower than exact optimum", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.muted,
  }));
  card(s, 9.2, 2.0, XR - 9.2, 2.05, { label: "ORIGINAL DT-FM", head: `${Math.round(Math.min(...g.dtfm))}–${Math.round(Math.max(...g.dtfm))}%`, body: "slower than the optimum" });
  card(s, 9.2, 4.25, XR - 9.2, 2.2, { label: "ADAEVOLVE", head: `≤ ${Math.max(...g.adaevolve)}%`, body: `at every size; EvoX up to ${Math.max(...g.evox)}% at N64`, accent: true });
}

// 17. C4 A100
{
  const a = D.a100;
  const s = content(SEC[5], "STEP 4 · VERIFY", `On real GPUs too: ${a.geo}× faster than DT-FM`, "8 A100 GPUs (N = 8), three networks not used in the search · seconds per training iteration");
  s.addChart(pres.charts.BAR, [
    { name: "DT-FM placement", labels: ["Topology A", "Topology B", "Topology C"], values: a.dtfm },
    { name: `${D.main} placement`, labels: ["Topology A", "Topology B", "Topology C"], values: a.main },
  ], Object.assign({}, chartFrame, {
    x: X0, y: 2.0, w: 7.6, h: 4.45, barDir: "col", barGrouping: "clustered", chartColors: [HEX.gray, HEX.orange],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFormatCode: "0\" s\"", showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd",
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.ink, barGapWidthPct: 60,
  }));
  card(s, 8.85, 2.0, XR - 8.85, 2.05, { label: "MEASURED", head: `${a.geo}× (geomean)`, body: "faster on all three", accent: true });
  card(s, 8.85, 4.25, XR - 8.85, 2.2, { label: "SIMULATOR SAID", head: `${a.sim}×`, body: "close to the measured gain" });
}

// Qualitative example: DT-FM's and AdaEvolve's placements on topology A (adrs_N8_s100 runs, measured on A100)
{
  // pod -> region and inter-pod delay (ms), from adrs/dtfm_placement/output/a100_N8_heldout_val.json (N8_s100)
  const region = [1, 2, 1, 1, 3, 2, 3, 4];
  const RD = { "1,1": 3.5, "2,2": 1.6, "3,3": 3.2, "4,4": 4.6, "1,2": 58.0, "1,3": 21.7, "1,4": 40.1, "2,3": 74.5, "2,4": 52.8, "3,4": 21.7 };
  const delay = (p, q) => { const a = Math.min(region[p], region[q]), c = Math.max(region[p], region[q]); return RD[`${a},${c}`]; };
  const s = content(SEC[5], "STEP 4 · VERIFY", "Why it is faster: one network, two placements", "Topology A (N = 8): GPUs in 4 regions R1–R4 · numbers = link delay in ms, orange ≥ 50 ms · measured seconds per iteration");
  const panel = (x0, name, secs, rankMap, main) => {
    const pod = {}; rankMap.forEach((r, p) => { pod[`${r % 4},${Math.floor(r / 4)}`] = p; });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0, y: 1.95, w: 5.55, h: 3.95, rectRadius: 0.08, fill: { color: main ? COL.tintBlue : COL.white }, line: { color: main ? COL.blue : COL.border, width: 1 } });
    tb(s, [b(name, main ? COL.orange : COL.navy), t(`   ${secs} s / iteration`)], { x: x0 + 0.25, y: 2.1, w: 5.0, h: 0.4, fontSize: 20 });
    const gx = x0 + 0.45, gy = 3.0, bw = 0.72, bh = 0.5, dx = 1.38, dy = 1.45;
    let maxPP = 0, maxDP = 0;
    for (let st = 0; st < 4; st++) tb(s, `stage ${st}`, { x: gx + st * dx - 0.2, y: 2.6, w: bw + 0.4, h: 0.28, fontSize: 13, color: COL.muted, align: "center" });
    for (let r = 0; r < 2; r++) for (let st = 0; st < 3; st++) {
      const d = delay(pod[`${st},${r}`], pod[`${st + 1},${r}`]); maxPP = Math.max(maxPP, d); const slow = d >= 50;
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
  };
  panel(X0, "DT-FM", D.a100.dtfm[0], [3, 6, 2, 1, 5, 7, 4, 0], false);
  panel(XR - 5.55, "AdaEvolve", D.a100.main[0], [5, 0, 1, 3, 2, 4, 7, 6], true);
  tb(s, [t("DT-FM keeps pipelines inside regions but pays for it on its slowest links; AdaEvolve keeps each stage’s two copies "), b("close", COL.blue), t(" and stays off the 75 ms link")],
    { x: X0, y: 6.0, w: CW, h: 0.7, fontSize: 18, color: COL.navy });
}

// 18. C4 limitation
{
  const s = content(SEC[5], "STEP 4 · VERIFY", "What real GPUs taught us: slow hops add up", "One 8-GPU network; the lower placement comes from a separate search that optimizes the simulator directly");
  const rows = [
    { name: "DT-FM placement", y: 2.75, slow: [[2, "39 ms"]], hops: 1 },
    { name: "Simulator-optimized placement", y: 5.0, slow: [[0, "30 ms"]], hops: 4, second: [[0, "39 ms"], [1, "39 ms"], [2, "30 ms"]] },
  ];
  const x0 = 1.25, dx = 1.75, d = 0.5;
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
  card(s, 8.85, 2.0, XR - 8.85, 1.3, { label: "SIMULATOR", body: "Lower placement is 2% faster" });
  card(s, 8.85, 3.45, XR - 8.85, 1.3, { label: "MEASURED", body: [t("Lower placement is "), b("22% slower", COL.orange)], accent: true });
  card(s, 8.85, 4.9, XR - 8.85, 1.45, { label: "WHY", body: "Every slow hop adds its delay to each micro-batch" });
}

// 19. Summary
pres.addSection({ title: SEC[6] });
{
  const s = content(SEC[6], "SUMMARY", "Takeaways", null);
  const summary = [
    "Distance hurts more than bandwidth suggests: the TCP window caps far links, and DT-FM’s cost model misses it",
    `A simulator fitted to 120 real runs orders ${D.validation.pairs_pct}% of placement pairs right on unseen networks; DT-FM’s cost model ${D.validation.cm_pairs_pct}%`,
    `An LLM-evolved placement algorithm is ${D.train.adaevolve.toFixed(2)}× faster than DT-FM (${D.heldout.adaevolve.toFixed(2)}× on unseen networks), for $2.68`,
    `On new networks of 16–128 GPUs it is within ${Math.max(...D.gap.adaevolve)}% of the optimum (DT-FM: up to ${Math.round(Math.max(...D.gap.dtfm))}%); real GPUs train ${D.a100.geo}× faster`,
  ];
  summary.forEach((text, i) => {
    const y = 2.05 + i * 0.98;
    numDot(s, X0, y + 0.06, i + 1, 0.42);
    tb(s, text, { x: X0 + 0.7, y, w: CW - 0.7, h: 0.85, fontSize: 20, color: COL.navy });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X0, y: 6.05, w: CW, h: 0.6, rectRadius: 0.06, fill: { color: COL.tint }, line: { color: COL.tint } });
  tb(s, "Limits: real-GPU checks only at N = 8 · the simulator does not count accumulated slow hops", { x: X0 + 0.25, y: 6.05, w: CW - 0.5, h: 0.6, fontSize: 16, color: INK, valign: "middle" });
}

// 20. End
{
  const s = pres.addSlide({ masterName: "END_DARK", sectionTitle: SEC[6] });
  s.addText("Thank you", { placeholder: "title" });
}

(async () => {
  const out = process.argv[2] || "deck.pptx";
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
