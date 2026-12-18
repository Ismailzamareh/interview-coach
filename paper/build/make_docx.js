const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, SectionType, LevelFormat, VerticalAlign,
} = require("docx");

const FONT = "Times New Roman";
const SZ = 20; // 10 pt

// simple inline markup: **bold**, *italic*
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: SZ, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: SZ, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size: SZ, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: SZ, ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.run || {}), alignment: opts.align || AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? undefined : { firstLine: 200 }, spacing: { after: 40, line: 240 },
});
const H1 = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: SZ, smallCaps: true })],
  alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
});
const H2 = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: SZ, italics: true })],
  spacing: { before: 100, after: 40 }, keepNext: true,
});
const BUL = (text) => new Paragraph({
  children: runs(text), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 30 },
});
const CAP = (text) => new Paragraph({
  children: runs(text, { size: 16 }), alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 120 },
});
const TCAP = (text) => new Paragraph({
  children: runs(text, { size: 16 }), alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
});

// tables (column width = 3.5 in = 5040 DXA)
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(rows, widths, boldRows = [], ruleAfter = []) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: rows.map((r, i) => new TableRow({
      children: r.map((c, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
        margins: { top: 20, bottom: 20, left: 60, right: 60 },
        borders: {
          top: i === 0 ? thin : none, left: none, right: none,
          bottom: (i === 0 || i === rows.length - 1 || ruleAfter.includes(i)) ? thin : none,
        },
        children: [new Paragraph({
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: runs(c, { size: 16, bold: i === 0 || boldRows.includes(i) }),
        })],
      })),
    })),
  });
}
const img = (file, w, h) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 80 },
  children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: w, height: h } })],
});

// ------------------------------------------------------------------ content (generated from paper_body.tex by tex2blocks.py)
const D = JSON.parse(fs.readFileSync("blocks.json", "utf8"));
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: D.title, font: FONT, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Ismail Zamareh", font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "MSc in AI and Data Analytics, Palestine Ahliya University, Bethlehem, Palestine", font: FONT, size: 18, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "ismail.zamareh@gmail.com", font: FONT, size: 18, italics: true })] }),
];
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"];
let sec = 0, sub = 0;
const before = [], wide = [], after = [];
let target = before;
for (const b of D.blocks) {
  if (b.t === "abstract") target.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 }, children: [
      new TextRun({ text: "Abstract—", bold: true, italics: true, font: FONT, size: 18 }), ...runs(b.x, { bold: true, size: 18 })] }));
  else if (b.t === "keywords") target.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: [
      new TextRun({ text: "Index Terms—", bold: true, italics: true, font: FONT, size: 18 }), new TextRun({ text: b.x, bold: true, font: FONT, size: 18 })] }));
  else if (b.t === "h1") {
    const unnumbered = ["Acknowledgment"].includes(b.x);
    if (!unnumbered) { sub = 0; target.push(H1(`${ROMAN[sec++]}. ${b.x}`)); } else target.push(H1(b.x));
  }
  else if (b.t === "h2") target.push(H2(`${String.fromCharCode(65 + sub++)}. ${b.x}`));
  else if (b.t === "p") target.push(P(b.x));
  else if (b.t === "bul") target.push(BUL(b.x));
  else if (b.t === "fig" && !b.wide) { target.push(img(b.file, 330, 183)); target.push(CAP(b.cap)); }
  else if (b.t === "fig" && b.wide) { wide.push(img(b.file, 680, 206)); wide.push(CAP(b.cap)); target = after; }
  else if (b.t === "table") {
    target.push(TCAP(b.cap));
    const ncol = b.rows[0].length;
    const widths = ncol === 5 ? [2040, 750, 750, 750, 750] : ncol === 4 ? [2040, 800, 1200, 1000] : (b.cap.startsWith("TABLE I.") ? [2940, 850, 1250] : [2440, 1450, 1150]);
    target.push(table(b.rows, widths, b.bold, b.rule.filter((r) => r > 0)));
  }
}
const body = before, figResults = wide, body2 = [...after, H1("References")];
const refs = D.refs.map((r, i) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, indent: { left: 360, hanging: 360 }, spacing: { after: 30 },
  children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 16 }), ...runs(r, { size: 16 })],
}));

// ------------------------------------------------------------------ layout: IEEE conference (US Letter)
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const twoCol = { count: 2, space: 360, equalWidth: true };
const doc = new Document({
  creator: "Ismail Zamareh",
  title: "Frozen Foundation Encoders and Linear Stacking Surpass the ChaLearn Job-Interview Benchmark",
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: body },
    { properties: { page, type: SectionType.CONTINUOUS }, children: figResults },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: [...body2, ...refs] },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("paper.docx", b); console.log("wrote paper.docx"); });
