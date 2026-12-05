"""Apply the course report format to a pandoc-generated DOCX.

Pandoc gives correct content and native Word equations, but its default
document is Letter-sized with Calibri and generous paragraph spacing.  This
script rewrites the two OOXML parts that control layout:

* ``word/styles.xml`` -- Times New Roman everywhere, 12 pt body text, 8/10 pt
  captions, compact single-spaced paragraphs;
* ``word/document.xml`` -- A4 page size, 2.5 cm margins, and ruled tables.

Run after pandoc, before exporting to PDF::

    pandoc final_report.md -o final_report.docx
    python format_docx.py final_report.docx
"""

import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}


def q(tag):
    return f"{{{W}}}{tag}"


def set_fonts(rpr):
    """Force Times New Roman and strip theme font references."""
    for old in rpr.findall(q("rFonts")):
        rpr.remove(old)
    fonts = etree.SubElement(rpr, q("rFonts"))
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(q(attr), "Times New Roman")
    rpr.insert(0, fonts)


def set_size(rpr, half_points):
    for tag in ("sz", "szCs"):
        for old in rpr.findall(q(tag)):
            rpr.remove(old)
    for tag in ("sz", "szCs"):
        el = etree.SubElement(rpr, q(tag))
        el.set(q("val"), str(half_points))


def set_spacing(ppr, before=0, after=0, line=240):
    for old in ppr.findall(q("spacing")):
        ppr.remove(old)
    sp = etree.SubElement(ppr, q("spacing"))
    sp.set(q("before"), str(before))
    sp.set(q("after"), str(after))
    sp.set(q("line"), str(line))
    sp.set(q("lineRule"), "auto")


def style_map(root):
    return {s.get(q("styleId")): s for s in root.findall(q("style"))}


def rpr_of(style):
    rpr = style.find(q("rPr"))
    if rpr is None:
        rpr = etree.SubElement(style, q("rPr"))
    return rpr


def ppr_of(style):
    ppr = style.find(q("pPr"))
    if ppr is None:
        ppr = etree.SubElement(style, q("pPr"))
    return ppr


def format_styles(xml):
    root = etree.fromstring(xml)
    defaults = root.find(q("docDefaults"))
    if defaults is not None:
        rpr = defaults.find(f"{q('rPrDefault')}/{q('rPr')}")
        if rpr is not None:
            set_fonts(rpr)
            set_size(rpr, 24)
        ppr = defaults.find(f"{q('pPrDefault')}/{q('pPr')}")
        if ppr is not None:
            set_spacing(ppr)

    styles = style_map(root)
    body = {"Normal", "BodyText", "FirstParagraph", "BodyTextChar"}
    headings = {"Heading1": 28, "Heading2": 24, "Heading3": 24}
    small = {"Title": 32, "Author": 24, "Date": 24,
             "Caption": 20, "ImageCaption": 20, "TableCaption": 20,
             "Compact": 20}

    for sid, style in styles.items():
        rpr = style.find(q("rPr"))
        if rpr is None:
            rpr = etree.SubElement(style, q("rPr"))
        set_fonts(rpr)
        if sid in headings:
            set_size(rpr, headings[sid])
        elif sid in small:
            set_size(rpr, small[sid])
        elif sid in body:
            set_size(rpr, 24)
        # Headings in the default pandoc theme are blue; make them black.
        for color in rpr.findall(q("color")):
            rpr.remove(color)

        ppr = style.find(q("pPr"))
        if ppr is None:
            ppr = etree.SubElement(style, q("pPr"))
        if sid == "Heading1":
            set_spacing(ppr, before=200, after=60)
        elif sid in ("Heading2", "Heading3"):
            set_spacing(ppr, before=140, after=40)
        elif sid in ("Caption", "ImageCaption", "TableCaption"):
            set_spacing(ppr, before=60, after=100)
        elif sid in ("Title", "Author", "Date"):
            set_spacing(ppr, before=0, after=40)
        else:
            set_spacing(ppr, before=0, after=0)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8",
                          standalone=True)


def add_borders(tbl):
    pr = tbl.find(q("tblPr"))
    if pr is None:
        pr = etree.SubElement(tbl, q("tblPr"))
    for old in pr.findall(q("tblW")):
        pr.remove(old)
    width = etree.Element(q("tblW"))
    width.set(q("type"), "pct")
    width.set(q("w"), "5000")
    pr.insert(0, width)

    for old in pr.findall(q("tblBorders")):
        pr.remove(old)
    borders = etree.SubElement(pr, q("tblBorders"))
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = etree.SubElement(borders, q(edge))
        el.set(q("val"), "single")
        el.set(q("sz"), "4")
        el.set(q("space"), "0")
        el.set(q("color"), "808080")

    for old in pr.findall(q("tblCellMar")):
        pr.remove(old)
    mar = etree.SubElement(pr, q("tblCellMar"))
    for side, amount in (("top", 20), ("left", 70),
                         ("bottom", 20), ("right", 70)):
        el = etree.SubElement(mar, q(side))
        el.set(q("w"), str(amount))
        el.set(q("type"), "dxa")


# Column widths in twips for the A4 text area (11906 - 2 * 1417 = 9072).
# Pandoc emits eight equal 990-twip columns, which is too narrow for
# "26,069.9524" and makes numbers wrap onto a second line.
TABLE_WIDTHS = {
    "Table 1": (1250, 950, 1750, 750, 750, 900, 1150, 1572),
    "Table 2": (1150, 850, 850, 850, 1150, 1150, 1000, 2072),
}


def set_widths(tbl, widths):
    """Fix the column widths so numeric cells never wrap."""
    pr = tbl.find(q("tblPr"))
    for old in pr.findall(q("tblW")):
        pr.remove(old)
    width = etree.Element(q("tblW"))
    width.set(q("type"), "dxa")
    width.set(q("w"), str(sum(widths)))
    pr.insert(0, width)

    grid = tbl.find(q("tblGrid"))
    if grid is None:
        grid = etree.SubElement(tbl, q("tblGrid"))
    for old in grid.findall(q("gridCol")):
        grid.remove(old)
    for w in widths:
        col = etree.SubElement(grid, q("gridCol"))
        col.set(q("w"), str(w))

    for row in tbl.findall(q("tr")):
        cells = row.findall(q("tc"))
        for cell, w in zip(cells, widths):
            tcpr = cell.find(q("tcPr"))
            if tcpr is None:
                tcpr = etree.Element(q("tcPr"))
                cell.insert(0, tcpr)
            for old in tcpr.findall(q("tcW")):
                tcpr.remove(old)
            tcw = etree.Element(q("tcW"))
            tcw.set(q("w"), str(w))
            tcw.set(q("type"), "dxa")
            tcpr.insert(0, tcw)


def keep_together(tbl):
    """Keep all rows on one page and repeat the header if the table splits."""
    rows = tbl.findall(q("tr"))
    for i, row in enumerate(rows):
        trpr = row.find(q("trPr"))
        if trpr is None:
            trpr = etree.Element(q("trPr"))
            row.insert(0, trpr)
        trpr.append(etree.Element(q("cantSplit")))
        if i == 0:
            trpr.append(etree.Element(q("tblHeader")))
        if i < len(rows) - 1:
            for p in row.findall(q("p")):
                ppr = p.find(q("pPr"))
                if ppr is None:
                    ppr = etree.Element(q("pPr"))
                    p.insert(0, ppr)
                for old in ppr.findall(q("keepNext")):
                    ppr.remove(old)
                kn = etree.Element(q("keepNext"))
                pos = 1 if ppr.find(q("pStyle")) is not None else 0
                ppr.insert(pos, kn)


def format_document(xml):
    root = etree.fromstring(xml)

    # Centre display equations and figures (paragraphs that contain only a
    # drawing).  Captions are separate paragraphs and stay left-aligned.
    for p in root.iter(q("p")):
        if p.find(".//" + q("drawing")) is None:
            continue
        text = "".join((t.text or "") for t in p.iter(q("t")))
        if text.strip():
            continue
        ppr = p.find(q("pPr"))
        if ppr is None:
            ppr = etree.Element(q("pPr"))
            p.insert(0, ppr)
        for old in ppr.findall(q("jc")):
            ppr.remove(old)
        jc = etree.Element(q("jc"))
        jc.set(q("val"), "center")
        pos = 1 if ppr.find(q("pStyle")) is not None else 0
        ppr.insert(pos, jc)

    for tbl in root.iter(q("tbl")):
        add_borders(tbl)
        caption = tbl.find(q("tblPr")).find(q("tblCaption"))
        text = caption.get(q("val"), "") if caption is not None else ""
        for key, widths in TABLE_WIDTHS.items():
            if text.startswith(key):
                set_widths(tbl, widths)
                keep_together(tbl)
                break
        rows = tbl.findall(q("tr"))
        if rows:
            for cell in rows[0].findall(q("tc")):
                tcpr = cell.find(q("tcPr"))
                if tcpr is None:
                    tcpr = etree.SubElement(cell, q("tcPr"))
                shd = etree.SubElement(tcpr, q("shd"))
                shd.set(q("val"), "clear")
                shd.set(q("color"), "auto")
                shd.set(q("fill"), "EEF2F6")

    sect = root.find(q("body")).find(q("sectPr"))
    if sect is None:
        sect = etree.SubElement(root.find(q("body")), q("sectPr"))
    for old in sect.findall(q("pgSz")):
        sect.remove(old)
    pg = etree.SubElement(sect, q("pgSz"))
    pg.set(q("w"), "11906")     # A4 width in twips
    pg.set(q("h"), "16838")
    for old in sect.findall(q("pgMar")):
        sect.remove(old)
    mar = etree.SubElement(sect, q("pgMar"))
    for side, value in (("top", 1417), ("right", 1417),
                        ("bottom", 1417), ("left", 1417),
                        ("header", 708), ("footer", 708), ("gutter", 0)):
        mar.set(q(side), str(value))

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8",
                          standalone=True)


def main(path):
    path = Path(path)
    with zipfile.ZipFile(path) as zin:
        items = {name: zin.read(name) for name in zin.namelist()}
    items["word/styles.xml"] = format_styles(items["word/styles.xml"])
    items["word/document.xml"] = format_document(items["word/document.xml"])
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    tmp.replace(path)
    print(f"[ok] formatted {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "final_report.docx")
