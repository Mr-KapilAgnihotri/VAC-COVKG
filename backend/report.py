"""
PDF EXPORT: turns a conversation into a printable report, charts included (adapted from the prototype).

    build_pdf(turns, meta) -> bytes

`turns` is the list of answers exactly as the API / chat screen holds them
(the dicts returned by Answer.to_dict(), which carry asked_at / answered_at).

How the pieces fit
------------------
  * ReportLab (platypus) lays out the document: headings, paragraphs, tables,
    images, page numbers. It is pure Python, so it works the same on Windows.
  * Each chart is still a Plotly figure (JSON). Kaleido, Plotly's official image
    exporter, renders it to a PNG by drawing it in a headless Chrome browser.
    If no Chrome is found, Plotly can download one once (pio.get_chrome()).
  * Maps need country outlines (TopoJSON). We serve the bundled copy in
    frontend/static/topojson from a tiny local web server, so rendering a map
    never depends on Plotly's website.
  * If a chart cannot be rendered (no browser, no internet for the one-time
    download), the PDF is still produced, with a short note in place of the image.
"""
from __future__ import annotations

import functools
import http.server
import io
import re
import logging
import socketserver
import threading
from datetime import datetime
from xml.sax.saxutils import escape

import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from backend import config

log = logging.getLogger(__name__)
for _noisy in ("kaleido", "choreographer", "logistro"):   # the image exporter chats a lot at INFO
    logging.getLogger(_noisy).setLevel(logging.WARNING)

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm
CONTENT_W = PAGE_W - 2 * MARGIN
IMG_PX_W = 1000                      # render width in pixels (scale 2 for sharp print)
SOURCE_NAMES = {"mirror": "SPARQL (local mirror)", "remote": "SPARQL (remote endpoint)"}
INK = colors.HexColor("#1f1f1d")
MUTED = colors.HexColor("#6b6a65")
RULE = colors.HexColor("#d9d8d2")
ACCENT = colors.HexColor("#2a78d6")

# The built-in PDF fonts (Helvetica) cover Western European text (ä, ö, ü, ß ...)
# but not every symbol. Replace the few symbols our answers use.
_SUBST = {"≥": ">=", "≤": "<=", "→": "->", "↪": "->", "✅": "", "×": "x", "−": "-",
          "\u2009": " ", "\u202f": " ", "\u2007": " ", "\u200b": "", "\u2248": "~",
          "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2043": "-"}     # the LLM likes unbreakable hyphens


def engine_name(a: dict) -> str:
    name = SOURCE_NAMES.get(a.get("source") or "", "Assistant")
    return name + (", cached" if a.get("cached") else "")


def clean_text(text) -> str:
    s = "" if text is None else str(text)
    for a, b in _SUBST.items():
        s = s.replace(a, b)
    return s.encode("cp1252", errors="replace").decode("cp1252")


def _p(text) -> str:
    """Text made safe for a ReportLab Paragraph (which reads a little XML)."""
    return escape(clean_text(text))


def _rich(text) -> str:
    """Like _p, but keeps the chat's **bold** and line breaks."""
    s = _p(text)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.replace("\n\n", "<br/><br/>").replace("\n", "<br/>")


COMPACT = {"cp": "http://bike-csecu.com/datasets/covid/cdw/covProperty#",
           "ca": "http://bike-csecu.com/datasets/covid/cdw/covAttribute#",
           "qb": "http://purl.org/linked-data/cube#"}


def compact_sparql(q: str) -> str:
    """Full IRIs -> prefixed names (cp:Confirmed), with the PREFIX lines added: still valid SPARQL,
    about half as long, so a query fits on the page."""
    used = []
    for p, iri in COMPACT.items():
        new = re.sub(rf"<{re.escape(iri)}(\w+)>", rf"{p}:\1", q)
        if new != q:
            used.append(p)
            q = new
    q = "\n".join(line for line in q.splitlines() if not any(line.startswith(f"PREFIX {p}:") for p in used))
    return "\n".join(f"PREFIX {p}: <{COMPACT[p]}>" for p in used) + ("\n" if used else "") + q


def fmt_time(iso: str | None, with_date: bool = True) -> str:
    if not iso:
        return ""
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return t.strftime("%d %b %Y, %H:%M:%S" if with_date else "%H:%M:%S")


def seconds_between(a: str | None, b: str | None) -> float | None:
    try:
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# chart -> PNG
# ---------------------------------------------------------------------------
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):          # keep the console clean
        pass


@functools.lru_cache(maxsize=1)
def _topojson_url() -> str:
    """Start (once) a tiny local web server for the bundled map outlines."""
    folder = config.ROOT / "frontend" / "static" / "topojson"
    handler = functools.partial(_Quiet, directory=str(folder))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/"


_chrome_tried = False


def chart_png(chart_json: str) -> tuple[bytes | None, str | None]:
    """Render one Plotly chart (JSON) to PNG bytes. Returns (png, error_message)."""
    global _chrome_tried
    try:
        fig = pio.from_json(chart_json)
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable chart ({exc.__class__.__name__})"
    # printed on white paper: solid white background, dark text
    fig.update_layout(paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#1f1f1d"))
    fig.update_xaxes(automargin=True)            # never cut off long district names on the axes
    fig.update_yaxes(automargin=True)
    height = int(fig.layout.height or 460)
    if any(t.type in ("scattergeo", "choropleth") for t in fig.data):
        pio.defaults.topojson = _topojson_url()
    for attempt in range(2):
        try:
            return fig.to_image(format="png", width=IMG_PX_W, height=height, scale=2), None
        except Exception as exc:  # noqa: BLE001
            msg = f"{exc.__class__.__name__}: {exc}"
            needs_chrome = "chrome" in msg.lower() or "browser" in msg.lower()
            if attempt == 0 and needs_chrome and not _chrome_tried:
                _chrome_tried = True
                try:                                      # one-time download of a headless Chrome
                    log.warning("No Chrome found for chart images; downloading one (one time only)...")
                    pio.get_chrome()
                    continue
                except Exception as exc2:  # noqa: BLE001
                    msg = f"could not obtain Chrome ({exc2.__class__.__name__})"
            log.warning("Chart image failed: %s", msg)
            return None, msg[:200]
    return None, "chart image failed"


# ---------------------------------------------------------------------------
# document
# ---------------------------------------------------------------------------
def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20,
                                leading=24, textColor=INK, alignment=TA_LEFT, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                             leading=16, textColor=INK, spaceBefore=4, spaceAfter=3),
        "body": ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10,
                               leading=14, textColor=INK, spaceAfter=6),
        "meta": ParagraphStyle("m", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.5,
                               leading=11, textColor=MUTED, spaceAfter=4),
        "note": ParagraphStyle("n", parent=ss["BodyText"], fontName="Helvetica-Oblique", fontSize=9,
                               leading=12, textColor=MUTED, spaceAfter=6),
        "cell": ParagraphStyle("c", parent=ss["BodyText"], fontName="Helvetica", fontSize=8,
                               leading=10, textColor=INK),
        "cellh": ParagraphStyle("ch", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=8,
                                leading=10, textColor=INK, splitLongWords=1),
        "code": ParagraphStyle("code", parent=ss["BodyText"], fontName="Courier", fontSize=6.5,
                               leading=8, textColor=INK, spaceAfter=6),
    }


def _table(rows: list[list], st, col_widths=None, header=True) -> Table:
    data = [[Paragraph(_p(c), st["cellh"] if (header and i == 0) else st["cell"]) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK if header else RULE),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def _cell(v) -> str:
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return "" if v is None else str(v)


def _data_table(rows: list[dict], st, max_rows: int = 12, max_cols: int = 6):
    if not rows:
        return None
    cols = [c for c in rows[0].keys() if c not in ("lat", "lon")][:max_cols]
    body = [[_cell(r.get(c)) for c in cols] for r in rows[:max_rows]]
    out = [_table([cols] + body, st)]
    if len(rows) > max_rows:
        out.append(Paragraph(_p(f"... {len(rows) - max_rows} more rows (see the chat for all rows)"), st["meta"]))
    return out


def _sources(p: dict, st) -> list:
    """The compact Sources block: plain English only (IRIs and SPARQL are in the appendix)."""
    from backend import provenance as pv
    if not p.get("sources"):
        return []
    out = [Paragraph("Sources", st["cellh"])]
    if p.get("understood_as"):
        out.append(Paragraph("<b>Understood as:</b> " + _p(p["understood_as"]), st["meta"]))
    out += [Paragraph(_rich(line), st["meta"]) for line in pv.summary_lines(p)]
    if pv.formula_line(p):
        out.append(Paragraph("<b>How it was calculated:</b> " + _p(pv.formula_line(p)), st["meta"]))
    return [KeepTogether(out)]


def _appendix(i: int, a: dict, st) -> list:
    """Checks, calculations, rules, matched members, data files and the full SPARQL of one answer."""
    from backend import provenance as pv
    p = a.get("provenance") or {}
    out = [Paragraph(_p(f"{i}. {a.get('question', '')}"), st["h2"])]
    lines = [("passed: " if c["passed"] else "NOT passed: ") + c["name"] + (f" ({c['detail']})" if c["detail"] else "")
             for c in p.get("checks") or []]
    lines += ["Calculation: " + pv.calculation_line(c) for c in p.get("calculations") or []]
    lines += ["Counts: " + m["text"] for m in p.get("method") or []]
    lines += [f"{r['title']} ({r['data_set']}): {r['why']}" for r in p.get("rules") or []]
    lines += ["Not included: " + x for x in p.get("left_out") or []]
    out += [Paragraph(_p(x), st["meta"]) for x in lines]
    files = [[f"[{s['id']}]", s["dump_file"] or "", s["dump_date"] or "", s["named_graph"], s["sha256"] or ""]
             for s in p.get("sources") or [] if s["kind"] == "covkg"]
    if files:
        out += [_table([["Source", "Dump file", "Published", "Named graph", "SHA-256"]] + files, st,
                       [1.3 * cm, 4.2 * cm, 2.0 * cm, 4.6 * cm, CONTENT_W - 12.1 * cm]), Spacer(1, 6)]
    names = [[e["name"], e["level"], e["iri"], " ".join(e["links"].values()) or "none in CovKG"] for e in p.get("entities") or []]
    if names:
        out += [_table([["Name", "Kind", "CovKG IRI", "Outside links"]] + names, st,
                       [3.4 * cm, 2.4 * cm, 6.0 * cm, CONTENT_W - 11.8 * cm]), Spacer(1, 6)]
    purposes = p.get("queries") or []
    for n, q in enumerate(a.get("sparql") or [], 1):
        why = f" - {purposes[n - 1]['purpose']}" if n <= len(purposes) else ""
        out.append(Paragraph(_p(f"SPARQL {n} of {len(a['sparql'])}{why}"), st["cellh"]))
        out.append(Paragraph(_p(compact_sparql(q)).replace("\n", "<br/>").replace("  ", "&nbsp;&nbsp;"), st["code"]))
    return out


def _on_page(canvas, doc, title: str):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 1.1 * cm, clean_text(title))
    canvas.drawRightString(PAGE_W - MARGIN, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(turns: list[dict], meta: dict | None = None, render_charts: bool = True) -> tuple[bytes, dict]:
    """Build the report. Returns (pdf_bytes, stats) where stats counts charts rendered/failed."""
    meta = meta or {}
    st = _styles()
    title = meta.get("title", "CovKG Analytics Chatbot - conversation report")
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    stats = {"turns": len(turns), "charts": 0, "images": 0, "image_errors": []}
    story: list = []

    # ---- cover: what this is, and a one-line index of every question ----
    story.append(Paragraph(_p(title), st["title"]))
    story.append(Paragraph(_p(
        f"COVID-19 cases and deaths, 2020 to 2022, from the CovKG knowledge graph · generated "
        f"{fmt_time(generated)} · {len(turns)} question{'s' if len(turns) != 1 else ''}"
        + (f" · data: {meta['store']}" if meta.get("store") else "")
        + (f" · language model: {meta['llm']}" if meta.get("llm") else "")), st["meta"]))
    story.append(Spacer(1, 8))
    if turns:
        index = [["#", "Asked at", "Question", "Answered by"]]
        for i, a in enumerate(turns, 1):
            index.append([str(i), fmt_time(a.get("asked_at")), a.get("question", ""),
                          engine_name(a)])
        story.append(_table(index, st, [0.8 * cm, 3.6 * cm, CONTENT_W - 9.4 * cm, 5.0 * cm]))
    else:
        story.append(Paragraph("No questions were asked in this conversation.", st["body"]))

    # ---- one section per question ----
    for i, a in enumerate(turns, 1):
        story.append(PageBreak())
        head = [Paragraph(_p(f"{i}. {a.get('question', '')}"), st["h2"])]
        took = seconds_between(a.get("asked_at"), a.get("answered_at"))
        meta_line = (f"Asked {fmt_time(a.get('asked_at'))}"
                     + (f" · answered in {took:.1f} s" if took is not None else "")
                     + f" · {engine_name(a)}"
                     + (f" · {a['op']}" if a.get("op") else "")
                     + (" · text by the LLM (numbers checked)" if a.get("narration_source") == "llm" else ""))
        head.append(Paragraph(_p(meta_line), st["meta"]))
        if a.get("followup"):
            head.append(Paragraph(_p("Follow-up: " + a["followup"].replace("Follow-up to ", "to ", 1)), st["note"]))
        head.append(Paragraph(_rich(a.get("text", "")), st["body"]))
        for c in (a.get("caveats") or []) + (a.get("notes") or []):
            head.append(Paragraph(_p("Note: " + c), st["note"]))
        story.append(KeepTogether(head))

        if a.get("chart") and render_charts:
            stats["charts"] += 1
            png, err = chart_png(a["chart"])
            if png:
                img = Image(io.BytesIO(png))
                ratio = img.imageHeight / img.imageWidth
                w = CONTENT_W
                h = w * ratio
                max_h = PAGE_H - 2 * MARGIN - 4 * cm
                if h > max_h:                               # tall maps: shrink to fit the page
                    h, w = max_h, max_h / ratio
                img.drawWidth, img.drawHeight = w, h
                story.append(img)
                stats["images"] += 1
            else:
                stats["image_errors"].append(err)
                story.append(Paragraph(_p(f"[Chart image could not be created here: {err}. "
                                          "The interactive chart is in the chat.]"), st["note"]))
            story.append(Spacer(1, 6))
        elif a.get("chart"):
            stats["charts"] += 1

        tbl = _data_table(a.get("table") or [], st)
        if tbl:
            story.append(Paragraph("Data behind the chart", st["cellh"]))
            story.append(Spacer(1, 2))
            story.extend(tbl)
            story.append(Spacer(1, 6))
        story.extend(_sources(a.get("provenance") or {}, st))

    # ---- appendix: everything needed to check or repeat each answer ----
    detailed = [(i, a) for i, a in enumerate(turns, 1) if a.get("sparql")]
    if detailed:
        story.append(PageBreak())
        story.append(Paragraph("Appendix: verification details", st["title"]))
        for i, a in detailed:
            story.extend(_appendix(i, a, st))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN, title=clean_text(title),
                            author="CovKG Analytics Chatbot", subject="Conversation report")
    doc.build(story, onFirstPage=lambda c, d: _on_page(c, d, title),
              onLaterPages=lambda c, d: _on_page(c, d, title))
    return buf.getvalue(), stats
