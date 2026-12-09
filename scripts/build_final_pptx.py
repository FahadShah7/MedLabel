"""Build docs/MLOps_Final.pptx with only the Python standard library.

Windows Application Control blocks the lxml DLL that python-pptx needs, so this
writes a minimal Office Open XML package by hand.
"""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path("docs/MLOps_Final.pptx")

SLIDES = [
    (
        "MedLabel",
        [
            "PubMedQA yes / no / maybe answer classification",
            "BS Computer Science - MLOps Fall 2026",
            "Ameer Hamza (28308) · Fahad Shah (29255) · Ahmed Hassan Khan (29299)",
            "Live API: https://medlabel.onrender.com",
        ],
    ),
    (
        "Problem and solution",
        [
            "Biomedical questions need a grounded yes/no/maybe answer from evidence.",
            "Dataset: PubMedQA pqa_labeled - 1,000 expert-labeled pairs.",
            "Split: stratified 80/20 with seed 42 (800 train / 200 test).",
            "Primary metric: macro-F1 (handles class imbalance).",
            "Pipeline: data -> models -> FastAPI -> Docker -> CI -> Render.",
        ],
    ),
    (
        "Pipeline walkthrough",
        [
            "prepare_data.py - validate, profile, stratified split",
            "train.py + tune.py - 11 TF-IDF runs + 5-fold CV grid search",
            "evaluate_llm.py - prompt/model/temperature/parameter/retrieval sweeps",
            "build_index.py - Gemini embeddings for semantic search",
            "FastAPI - /predict, /decide, /answer, /explain, /stats",
            "Docker + GitHub Actions + Render - package, test, deploy, monitor",
        ],
    ),
    (
        "MLflow: classical results",
        [
            "Experiment medlabel: 11 configs. Winner logreg_uni_C1 = 0.403 (v2).",
            "Then make tune: 96-candidate 5-fold CV grid on train only.",
            "Served champion: logreg_cv_tuned C=3 -> test macro-F1 0.428 (v3).",
            "Also compared: unbalanced LR, NB, SVM, char n-grams, question-only.",
            "Artifacts: confusion matrix, CV chart, model registry champion.",
        ],
    ),
    (
        "Project Focus: LLM evaluation",
        [
            "Focus: MLflow experimentation + LLM-as-a-judge.",
            "Compared TF-IDF v3, Gemini Decision 1, generative Gemini.",
            "Swept prompts (incl. fewshot), models, temperature, top_p,",
            "context and retrieval methods. Gemini numbers unchanged by tune.",
            "On 200 Qs: generative 0.694; Decision 1 plain 0.681; TF-IDF 0.428.",
            "Decision 1 best calibrated (ECE 0.029). Judge ~0.87.",
        ],
    ),
    (
        "Retrieval: BM25 vs semantic vs hybrid",
        [
            "BM25 keyword search (Milestone 1).",
            "Semantic: gemini-embedding-001 cosine over 1,000 abstracts.",
            "Hybrid: reciprocal rank fusion of both rankings.",
            "Semantic recall@1 = 0.995 vs BM25 0.950 (200 test questions).",
            "Without the own abstract, models drop to about 0.16-0.30 F1.",
            "Takeaway: retrieval must find the right study.",
        ],
    ),
    (
        "Serving, Docker, CI, deployment",
        [
            "FastAPI with Pydantic validation and /docs.",
            "Dockerfile: multi-stage, non-root, HEALTHCHECK on /health.",
            "CI: lint -> test -> Docker build + smoke test -> GHCR.",
            "Live: https://medlabel.onrender.com",
            "Tag v2.0-milestone2 and image rollback via RUNBOOK.md.",
        ],
    ),
    (
        "Monitoring (demonstrable live)",
        [
            "/stats - counts, errors, latency, label mix.",
            "JSON request logs and X-Response-Time-Ms header.",
            "Sampled LLM-judge faithfulness on /answer.",
            "needs_review=true when confidence < 0.55.",
        ],
    ),
    (
        "Design trade-off",
        [
            "Chose Gemini Decision 1 over generative for the primary answer.",
            "Reason: higher macro-F1 and calibrated probabilities.",
            "Kept /answer for explanations with an LLM judge.",
            "Exact NumPy search over a vector DB for 1,000 abstracts.",
            "Render free tier for cost, accepting cold starts.",
        ],
    ),
    (
        "Live demo checklist",
        [
            "Wake https://medlabel.onrender.com/health",
            "Call /predict and /explain (BM25 and semantic)",
            "Compare /decide vs /answer on the same question",
            "Show /stats rising (count and latency)",
            "Show GitHub Actions green on the latest tag",
            "Show one MLflow comparison: Decision 1 vs TF-IDF",
            "Repo: https://github.com/FahadShah7/MedLabel",
        ],
    ),
]

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
  {overrides}
</Types>
"""

RELS_ROOT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>
"""

PRES_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>
  {slide_rels}
</Relationships>
"""

SLIDE_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>
"""

MASTER_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>
"""

LAYOUT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>
"""

THEME = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="MedLabel">
  <a:themeElements>
    <a:clrScheme name="MedLabel">
      <a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>
      <a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="122B4A"/></a:dk2>
      <a:lt2><a:srgbClr val="F7F4EF"/></a:lt2>
      <a:accent1><a:srgbClr val="0F6E56"/></a:accent1>
      <a:accent2><a:srgbClr val="C96442"/></a:accent2>
      <a:accent3><a:srgbClr val="5B7C99"/></a:accent3>
      <a:accent4><a:srgbClr val="8B7355"/></a:accent4>
      <a:accent5><a:srgbClr val="2A9D8F"/></a:accent5>
      <a:accent6><a:srgbClr val="E9C46A"/></a:accent6>
      <a:hlink><a:srgbClr val="0563C1"/></a:hlink>
      <a:folHlink><a:srgbClr val="954F72"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="MedLabel">
      <a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="MedLabel">
      <a:fillStyleLst>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
      </a:fillStyleLst>
      <a:lnStyleLst>
        <a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
        <a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
        <a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
      </a:lnStyleLst>
      <a:effectStyleLst>
        <a:effectStyle><a:effectLst/></a:effectStyle>
        <a:effectStyle><a:effectLst/></a:effectStyle>
        <a:effectStyle><a:effectLst/></a:effectStyle>
      </a:effectStyleLst>
      <a:bgFillStyleLst>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
      </a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>
"""

SLIDE_MASTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="F7F4EF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2"
   accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>
"""

SLIDE_LAYOUT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld name="Blank">
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>
"""


def text_paragraph(text: str, size: int, bold: bool = False) -> str:
    weight = ' b="1"' if bold else ""
    return f"""
      <a:p>
        <a:pPr marL="0" indent="0"><a:spcBef><a:spcPts val="120"/></a:spcBef></a:pPr>
        <a:r>
          <a:rPr lang="en-US" sz="{size * 100}"{weight} dirty="0">
            <a:solidFill><a:srgbClr val="1F2A37"/></a:solidFill>
            <a:latin typeface="Calibri"/>
          </a:rPr>
          <a:t>{escape(text)}</a:t>
        </a:r>
        <a:endParaRPr lang="en-US" sz="{size * 100}"/>
      </a:p>"""


def shape(shape_id: int, name: str, x, y, cx, cy, paragraphs: str, fill: str | None = None) -> str:
    fill_xml = (
        f"<a:solidFill><a:srgbClr val=\"{fill}\"/></a:solidFill>" if fill else "<a:noFill/>"
    )
    return f"""
      <p:sp>
        <p:nvSpPr><p:cNvPr id="{shape_id}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
        <p:spPr>
          <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          {fill_xml}
          <a:ln><a:noFill/></a:ln>
        </p:spPr>
        <p:txBody>
          <a:bodyPr wrap="square" rtlCol="0"/><a:lstStyle/>
          {paragraphs}
        </p:txBody>
      </p:sp>"""


def slide_xml(title: str, bullets: list[str]) -> str:
    title_paras = text_paragraph(title, 32, bold=True)
    body_paras = "".join(text_paragraph("•  " + b, 16) for b in bullets)
    # EMUs: 13.333" x 7.5" slide
    accent = shape(2, "Accent", 0, 0, 165100, 6858000, text_paragraph("", 12), fill="0F6E56")
    title_box = shape(3, "Title", 457200, 274320, 10972800, 914400, title_paras)
    body_box = shape(4, "Body", 457200, 1371600, 10972800, 5029200, body_paras)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="F7F4EF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {accent}
      {title_box}
      {body_box}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>
"""


def presentation_xml(n: int) -> str:
    ids = "\n".join(
        f'<p:sldId id="{256 + i}" r:id="rId{i + 3}"/>' for i in range(n)
    )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
 saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>
    {ids}
  </p:sldIdLst>
  <p:sldSz cx="12192000" cy="6858000"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>
"""


def main():
    OUT.parent.mkdir(exist_ok=True)
    n = len(SLIDES)
    overrides = "\n".join(
        f'  <Override PartName="/ppt/slides/slide{i}.xml" '
        f'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    slide_rels = "\n".join(
        f'  <Relationship Id="rId{i + 3}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        f'Target="slides/slide{i}.xml"/>'
        for i in range(1, n + 1)
    )
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES.format(overrides=overrides))
        zf.writestr("_rels/.rels", RELS_ROOT)
        zf.writestr("ppt/presentation.xml", presentation_xml(n))
        zf.writestr("ppt/_rels/presentation.xml.rels", PRES_RELS.format(slide_rels=slide_rels))
        zf.writestr("ppt/slideMasters/slideMaster1.xml", SLIDE_MASTER)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", MASTER_RELS)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", SLIDE_LAYOUT)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", LAYOUT_RELS)
        zf.writestr("ppt/theme/theme1.xml", THEME)
        for i, (title, bullets) in enumerate(SLIDES, start=1):
            zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml(title, bullets))
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", SLIDE_RELS)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {n} slides)")


if __name__ == "__main__":
    main()
