"""Typeset the Markdown overview with Pandoc and ReportLab."""
import argparse
import csv
import io
import itertools
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from pypdf import PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "output" / "pdf" / "量子漂移项目总览.pdf"
TEXT = HERE / "项目总览稿.md"
WIDTH, HEIGHT = A4
LEFT, BODY = 48, WIDTH - 96
NAVY, INK, TEAL = "#17364A", "#20333B", "#14675F"
SUB, LINE, PALE, SAND = "#435D65", "#C3D2D3", "#EAF4F1", "#F7EFE1"
REG, BOLD, SYMBOL = "OverviewRegular", "OverviewBold", "OverviewSymbols"


class HtmlTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.table, self.row, self.cell = [], None, None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table = []
        elif self.table is not None:
            if tag == "tr":
                self.row = []
            elif tag in ("th", "td"):
                self.cell = []
            elif tag == "br" and self.cell is not None:
                self.cell.append(" / ")

    def handle_endtag(self, tag):
        if self.table is None:
            return
        if tag in ("th", "td") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr":
            self.table.append(self.row)
        elif tag == "table":
            self.tables.append(self.table)
            self.table = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def data_table(spec):
    parts = spec.split()
    if parts[0] in ("born", "attraction", "four"):
        path = {"born": "report.html", "attraction": "attraction/report.html",
                "four": "attraction/four_tasks/results/report.html"}[parts[0]]
        parser = HtmlTables()
        parser.feed((ROOT / path).read_text(encoding="utf-8"))
        rows = parser.tables[int(parts[1])]
        repl = {"原论文式 Drifting": "吸引–排斥", "Drifting": "吸引–排斥",
                "加权局部漂移": "加权漂移", "直接概率比": "直接比",
                "正文中心差": "行中心差", "同预算，8 个潜变量": "同预算减半批量",
                "精确读数和梯度": "精确期望", "每个方法": "各法"}
        return [[repl.get(cell, cell).replace("比特 · ", "比特 ").replace("手写数字 / 4 维 PCA", "数字（4 维）")
                 for cell in row] for row in rows]
    directory = ROOT / "ensembles" / "results"
    if parts[0] == "scale":
        rows = csv_rows(directory / "scale-scale-0161eb4230" / "summary.csv")
        by = defaultdict(dict)
        for r in rows:
            if r["steps"] == "1200":
                by[(r["task"], int(r["n"]), int(r["copies"]))][r["method"]] = float(r["energy"])
        return [["目标", "比特", "拷贝/态", "默认", "选定", "同核 MMD", "吸引–排斥", "单温吸排"]] + [
            [t, str(n), f"{c:,}", *[f"{vals[m]:.4f}" if m in vals else "—"
                                    for m in ("default", "chosen", "mmd", "ar", "ar_mid")]]
            for (t, n, c), vals in sorted(by.items(), reverse=False)]
    if parts[0] == "ensemble":
        rows = csv_rows(directory / "full-6bb8ca678c" / "summary.csv")
        by = defaultdict(dict)
        for r in rows:
            if int(r["nfe"]) == (32 if r["method"] == "diffusion" else 1):
                by[(r["task"], r["qubits"])][r["method"]] = float(r["energy"])
        return [["目标", "比特", "对数比漂移", "同核 MMD", "吸引–排斥", "扩散 32 步"]] + [
            [t, n, *[f"{vals[m]:.4f}" for m in ("drift", "mmd", "attraction", "diffusion")]]
            for (t, n), vals in sorted(by.items())]
    raise ValueError(spec)


def refresh_tables():
    """Refresh only explicitly data-backed Markdown tables, retaining hand-edited prose."""
    source = TEXT.read_text(encoding="utf-8")
    pattern = r"^(<!-- 数据表: ([^\n]+?) -->\n)(?:\|[^\n]*\|(?:\n|$))+"

    def replace(match):
        rows = data_table(match[2])
        rows = [rows[0], ["---"] * len(rows[0]), *rows[1:]]
        lines = ["| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |"
                 for row in rows]
        return match[1] + "\n".join(lines) + "\n"

    refreshed, count = re.subn(pattern, replace, source, flags=re.MULTILINE)
    if count != source.count("<!-- 数据表:"):
        raise ValueError("数据表标记下须紧接一张 Markdown 表格")
    if refreshed != source:
        with TemporaryDirectory(dir=HERE) as temp:
            ready = Path(temp) / TEXT.name
            ready.write_text(refreshed, encoding="utf-8")
            os.replace(ready, TEXT)
    print(f"已核对 {count} 张由实验记录生成的 Markdown 表格。", flush=True)


def words(element):
    return "".join(element.itertext()).strip()


def pages():
    # Parse actual GFM, including escaped table pipes, multiline paragraphs and relative links.
    html = subprocess.run(["pandoc", "--from=gfm", "--to=html4", "--wrap=none", str(TEXT)],
                          check=True, capture_output=True, encoding="utf-8").stdout
    document = ET.fromstring("<article>" + html + "</article>")
    result = []
    group = "导读"
    toc_links = []
    chapters = []
    for node in document:
        tag, value = node.tag, words(node)
        if tag == "h2" and value != "阅读地图":
            group = value.replace(" ", "　", 1)
            chapters.append(node.get("id"))
            continue
        if tag in ("h1", "h2", "h3"):
            result.append(dict(group=group, title=value, blocks=[], source=""))
            continue
        if not result:
            raise ValueError("文稿须以一级标题开头")
        page = result[-1]
        blocks = page["blocks"]
        if tag in ("h4", "h5", "h6"):
            blocks.append(("head", value))
        elif tag == "table":
            blocks.append(("table", [[words(cell) for cell in row] for row in node.iter("tr")]))
        elif tag == "blockquote":
            for para in node:
                label = para.find("strong")
                if label is not None and not (para.text or "").strip() and label is para[0]:
                    name = words(label)
                    blocks.append(("call", name + "｜" + words(para)[len(name):].strip()))
                else:
                    blocks.append(("lead", words(para)))
        elif tag in ("ul", "ol"):
            if page["title"] == "阅读地图" and tag == "ul":
                toc_links.extend(unquote(a.get("href", "")) for a in node.iter("a"))
                blocks.append(("toc", ""))
            else:
                for index, item in enumerate(node, 1):
                    prefix = "• " if tag == "ul" else f"{index}. "
                    blocks.append(("body", prefix + words(item)))
        elif tag == "p":
            image = node.find("img")
            if image is not None:
                path = (HERE / unquote(image.attrib["src"])).resolve()
                blocks.append(("image", path.relative_to(ROOT).as_posix()))
            elif len(node) and node[0].tag == "strong" and words(node[0]) == "资料来源":
                page["source"] = value.removeprefix("资料来源").lstrip()
            elif len(node) == 1 and value == words(node[0]) and node[0].tag in ("em", "strong"):
                blocks.append(("note" if node[0].tag == "em" else "head", value))
            else:
                blocks.append(("body", value))
        else:
            raise ValueError(f"当前 PDF 版式尚未定义 {tag} 的排版：{value[:60]}")
    if toc_links != ["#" + chapter for chapter in chapters]:
        raise ValueError("请将阅读地图的目录链接与二级章标题对齐")
    return result


def register_fonts():
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, path in [(REG, folder / "Deng.ttf"), (BOLD, folder / "Dengb.ttf"),
                       (SYMBOL, folder / "cambria.ttc")]:
        pdfmetrics.registerFont(TTFont(name, str(path)))


def formatted(text, font):
    charmap = pdfmetrics.getFont(font).face.charToGlyph
    extra = pdfmetrics.getFont(SYMBOL).face.charToGlyph
    pieces = []
    for main, letters in itertools.groupby(text, lambda c: ord(c) in charmap):
        word = "".join(letters)
        if main:
            pieces.append(escape(word))
        else:
            missing = [c for c in word if ord(c) not in extra]
            if missing:
                raise ValueError(f"Missing printed glyphs: {missing}")
            pieces.append(f'<font name="{SYMBOL}">{escape(word)}</font>')
    return "".join(pieces)


def block_text(c, value, x, top, width, size, leading, color=INK, font=REG, center=False):
    style = ParagraphStyle("text", fontName=font, fontSize=size, leading=leading,
                           textColor=colors.HexColor(color), wordWrap="CJK",
                           alignment=TA_CENTER if center else 0,
                           splitLongWords=1, spaceAfter=0, spaceBefore=0)
    p = Paragraph(formatted(value, font), style)
    _, h = p.wrap(width, 2000)
    if c:
        p.drawOn(c, x, top - h)
    return h


def rect(c, x, y, w, h, color):
    if c:
        c.setFillColor(colors.HexColor(color))
        c.rect(x, y, w, h, stroke=0, fill=1)


def lab(c, value, x, y, size=10, color=SUB, font=REG, right=False):
    c.setFont(font, size)
    c.setFillColor(colors.HexColor(color))
    (c.drawRightString if right else c.drawString)(x, y, value)


def table(c, rows, y, f):
    count = len(rows[0])
    if not all(len(r) == count for r in rows):
        raise ValueError(rows)
    size = (10.3 if count < 6 else 9.5) * f
    line = size * 1.38
    pad = 5 * f
    # Give each column an explicit share of the available space based on its content.
    measured = []
    for j in range(count):
        widest = max(pdfmetrics.stringWidth(r[j], REG, size) for r in rows)
        measured.append(max(28, min(widest + 12, 250)))
    weights = [v / sum(measured) * BODY for v in measured]
    for i, row in enumerate(rows):
        face = REG if i else BOLD
        heights = [block_text(None, v, 0, 0, width - pad * 2, size, line, font=face)
                   for v, width in zip(row, weights)]
        h = max(heights) + (8 if i else 9) * f
        rect(c, LEFT, y-h, BODY, h, NAVY if i == 0 else ("#F1F5F5" if i % 2 else "#FFFFFF"))
        rect(c, LEFT, y-h, BODY, .4, LINE)
        x = LEFT
        for j, (v, w) in enumerate(zip(row, weights)):
            block_text(c, v, x+pad, y-4*f, w-2*pad, size, line,
                       "#FFFFFF" if i == 0 else INK, face,
                       center=(j != 0 and (not i or len(v) < 28)))
            x += w
        y -= h
    return y - 11*f




def contents(c, all_pages, y, f):
    for group, group_pages in itertools.groupby(enumerate(all_pages,1), key=lambda x:x[1]["group"]):
        items = list(group_pages)
        if group == "导读":
            continue
        start, end = items[0][0], items[-1][0]
        labels = "  /  ".join(p["title"] for _, p in items)
        h1 = block_text(c, group, LEFT+10, y, BODY-65, 12.2*f, 17*f, TEAL, BOLD)
        if c:
            lab(c, f"{start:02d} – {end:02d}", LEFT+BODY-2, y-11*f, 11*f, NAVY, BOLD, True)
        h2 = block_text(c, labels, LEFT+10, y-h1-2, BODY-53, 9.7*f, 14.2*f, SUB)
        rect(c, LEFT, y-h1-h2-6*f, BODY, .4, LINE)
        if c:
            c.linkRect("", f"p{start}", (LEFT,y-h1-h2-6*f,LEFT+BODY,y),relative=0,thickness=0)
        y -= h1+h2+15*f
    return y


def page_body(c, page, all_pages, start, f):
    y = start
    for kind, val in page["blocks"]:
        if kind == "table":
            y = table(c,val,y,f)
        elif kind == "toc":
            y = contents(c,all_pages,y,f)
        elif kind == "image":
            img = ImageReader(str(ROOT / val))
            pixels_x, pixels_y = img.getSize()
            width = BODY * f
            height = width * pixels_y / pixels_x
            if c:
                c.drawImage(img, LEFT+(BODY-width)/2, y-height, width, height, mask="auto")
            y -= height + 12*f
        elif kind == "call":
            tag, message = val.split("｜", 1)
            h = block_text(None,message,0,0,BODY-27,11.8*f,18*f,INK,BOLD)
            h += 35*f
            rect(c, LEFT, y-h, BODY, h, SAND if "边界" in tag else PALE)
            rect(c, LEFT, y-h, 3.2, h, TEAL)
            if c:
                lab(c,tag,LEFT+12,y-14*f,9*f,TEAL,BOLD)
            block_text(c,message,LEFT+12,y-21*f,BODY-27,11.8*f,18*f,NAVY,BOLD)
            y -= h+12*f
        else:
            size,leading,before,after,color,font = {
                "head":(13.4,19,7,5,TEAL,BOLD), "lead":(14.2,22,0,14,NAVY,REG),
                "body":(11.6,18.8,0,9,INK,REG), "note":(9.6,14.7,0,10,SUB,REG)
            }[kind]
            y -= before*f
            y -= block_text(c,val,LEFT,y,BODY,size*f,leading*f,color,font) + after*f
    return y


def render(path, collection):
    c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
    c.setTitle("量子漂移项目总览")
    c.setAuthor("quantum_drifting 项目")
    c.setSubject("方法、有限测量实验、纯态系综与错误平衡的实验和理论")
    prior = ""
    for i,page in enumerate(collection,1):
        group, title = page["group"], page["title"]
        key = f"p{i}"
        c.bookmarkPage(key)
        if group != prior:
            c.bookmarkHorizontalAbsolute("g"+str(i), HEIGHT)
            c.addOutlineEntry(group, "g"+str(i), 0, closed=False)
            prior = group
        c.addOutlineEntry(title, key, 1)
        rect(c,LEFT,HEIGHT-44,BODY,.7,LINE)
        lab(c,"量子漂移研究  /  项目总览",LEFT,HEIGHT-34,10,NAVY,BOLD)
        lab(c,group,LEFT+BODY,HEIGHT-34,10,TEAL,BOLD,True)
        heading_size = 33 if i == 1 else 26
        h = block_text(c,title,LEFT,HEIGHT-70,BODY,heading_size,heading_size*1.24,NAVY,BOLD)
        start = HEIGHT-70-h-17
        f = 1
        while page_body(None,page,collection,start,f)<90 and f>.805:
            f -= .015
        end = page_body(c,page,collection,start,f)
        if end < 73:
            raise ValueError(f"Page {i} overflows ({end:.1f}): {title}")
        if page["source"]:
            ht = block_text(None,page["source"],0,0,BODY,8.4,12)
            if ht > 30:
                raise ValueError(f"Long source note on page {i}")
            block_text(c,page["source"],LEFT,53+ht,BODY,8.4,12,SUB)
        rect(c,LEFT,43,BODY,.7,LINE)
        lab(c,"2026.11.30   /   实现与实验记录",LEFT,29,9,SUB)
        if i>2:
            lab(c,"目录",WIDTH/2-10,29,9,TEAL)
            c.linkRect("", "p2",(WIDTH/2-16,24,WIDTH/2+15,43),thickness=0)
        lab(c,f"{i:02d}  /  {len(collection):02d}",LEFT+BODY,29,9,NAVY,BOLD,True)
        c.showPage()
    c.save()


def evidence():
    edition = json.loads((HERE / "evidence.json").read_text(encoding="utf-8"))
    files = [ROOT / name for name in edition["files"]]
    for directory in edition["result_directories"]:
        files.extend(p for p in (ROOT / directory).iterdir() if p.is_file() and p.suffix in
                     {".csv",".json",".jsonl",".npz",".sqlite3",".md",".html"})
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-tables", action="store_true", help="从实验记录刷新带标记的表格")
    if parser.parse_args().refresh_tables:
        refresh_tables()
    register_fonts()
    OUT.parent.mkdir(exist_ok=True,parents=True)
    collection = pages()
    start = time.monotonic()
    last_update = start
    def update(stage, done, total, final=False):
        nonlocal last_update
        now = time.monotonic()
        if 0 < done < total and now - last_update < (0.4 if sys.stderr.isatty() else 10):
            return
        last_update = now
        elapsed = time.monotonic()-start
        state = f"{stage}  {done}/{total}  {elapsed:.1f} s"
        print(("\r"+state.ljust(85)) if sys.stderr.isatty() else state, file=sys.stderr,
              end="\n" if final or not sys.stderr.isatty() else "", flush=True)
    with TemporaryDirectory(dir=OUT.parent) as work:
        raw, ready = Path(work)/"pages.pdf", Path(work)/"complete.pdf"
        update("排版",0,len(collection))
        render(raw,collection)
        update("排版完成",len(collection),len(collection))
        pdf = PdfWriter(clone_from=str(raw))
        paths = evidence()
        for name,paths_in in [("experiment-records.zip",[p for p in paths if p.suffix!=".npz"]),
                              ("state-samples.zip",[p for p in paths if p.suffix==".npz"])]:
            blob = io.BytesIO()
            update(name,0,len(paths_in))
            with zipfile.ZipFile(blob,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
                for i,p in enumerate(paths_in,1):
                    archive.write(p, p.relative_to(ROOT).as_posix())
                    if i < len(paths_in):
                        update(name,i,len(paths_in))
            pdf.add_attachment(name,blob.getvalue())
            update(name,len(paths_in),len(paths_in))
        pdf.write(ready)
        os.replace(ready,OUT)
        update("PDF 已生成",len(collection),len(collection),True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nPDF 生成已中断。")
    except Exception:
        print("\nPDF 生成失败。", file=sys.stderr)
        raise
