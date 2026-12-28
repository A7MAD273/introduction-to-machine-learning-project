"""Build docs/milestone2_report.pdf from docs/milestone2_report.md.

Run from the project root (needs Google Chrome, Chromium or Edge):
    python -m pip install markdown beautifulsoup4 pypdf
    python docs/build_report.py

The .md file holds all the text. HTML comments in it (invisible on GitHub) say how the next
block looks in the PDF:
    <!-- cards:3 -->     list          -> cards, 3 per row      <!-- flow -->    numbered list -> arrows
    <!-- steps -->       numbered list -> timeline              <!-- kpis -->    table -> big numbers
    <!-- figs:2 -->      images        -> side by side          <!-- side:x -->  image + text next to it
    <!-- chart:name -->  a chart drawn here from the CSV files in outputs/
    <!-- end -->         ends a list, when another list follows
    <!-- table:name -->  a CSS class for the next table         <!-- toc -->     table of contents
"""

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
import pandas as pd
from bs4 import BeautifulSoup, Comment
from pypdf import PdfReader

DOCS = Path(__file__).resolve().parent
OUTPUTS = DOCS.parent / "outputs"
SOURCE = DOCS / "milestone2_report.md"
PDF = DOCS / "milestone2_report.pdf"

FLOW_ON = ("6", "8", "9", "10", "11")  # short sections: they do not start on a new page

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b9c0cc"
NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost",
         "RandomForest": "Random Forest", "kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}


# ---------------------------------------------------------------------------- charts (from the CSV files)

def bars(title, note, rows, series, fmt):
    """Horizontal bars. rows: [(name, [value of each series])], series: [(name, color)]."""
    top = max(v for _, values in rows for v in values)
    legend = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in series) if len(series) > 1 else ""
    body = ""
    for name, values in rows:
        lines = "".join(
            f'<div class="bar"><b style="width:{v / top * 86:.1f}%;background:{c}"></b><em>{fmt.format(v)}</em></div>'
            for v, (_, c) in zip(values, series))
        body += f'<div class="row"><div class="name">{name}</div><div class="plot">{lines}</div></div>'
    return (f'<figure class="chart"><div class="chart-head"><strong>{title}</strong><small>{note}</small>'
            f'<div class="legend">{legend}</div></div>{body}</figure>')


def chart_cleaning():
    return bars("Bookings left after each cleaning step", "", [
        ("Raw file", [79330]), ("No duplicates", [53428]), ("No impossible bookings", [53042])], [("", BLUE)], "{:,.0f}")


def chart_reg_mae():
    t = pd.read_csv(OUTPUTS / "regression_tuning.csv")
    return bars("CV error (MAE) before and after tuning", "Price units per night. Shorter is better.",
                [(NAMES.get(r.model, r.model), [r.baseline_cv_mae, r.tuned_cv_mae]) for r in t.itertuples()],
                [("baseline", GRAY), ("tuned", BLUE)], "{:.2f}")


def chart_clf_f1():
    base = pd.read_csv(OUTPUTS / "tables" / "classification_baseline_cv.csv").set_index("model")["f1"]
    tuned = pd.read_csv(OUTPUTS / "tables" / "classification_tuned_cv.csv").set_index("model")["f1"]
    return bars("CV F1 before and after tuning", "Longer is better.", [(NAMES[m], [base[m], tuned[m]]) for m in base.index],
                [("baseline", GRAY), ("tuned", BLUE)], "{:.3f}")


def chart_clf_repr():
    t = pd.read_csv(OUTPUTS / "tables" / "classification_pca_lda_cv.csv").pivot(
        index="model", columns="features", values="f1")
    return bars("CV F1 with the original, PCA and LDA features", "Tuned models. Longer is better.",
                [(NAMES[m], [t.loc[m, c] for c in ("original", "pca", "lda")]) for m in t.index],
                [("original (58 columns)", BLUE), ("PCA (25)", ORANGE), ("LDA (1)", AQUA)], "{:.3f}")


def chart_clu_sil():
    t = pd.read_csv(OUTPUTS / "tables" / "clustering_baseline_vs_tuned.csv").pivot(
        index="algorithm", columns="stage", values="silhouette")
    return bars("Silhouette before and after tuning", "Longer is better.",
                [(NAMES[m], [t.loc[m, "baseline"], t.loc[m, "tuned"]]) for m in ("kmeans", "agglomerative", "dbscan")],
                [("untuned", GRAY), ("tuned", BLUE)], "{:.3f}")


def chart_clu_share():
    t = pd.read_csv(OUTPUTS / "tables" / "clustering_cluster_profiles.csv").set_index("cluster")
    names = {0: "Typical bookings", 4: "Higher price", 3: "Solo travellers", 2: "Early planners", 1: "Long stays"}
    colors = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac"]
    inks = ["#fff", "#fff", "#fff", "#0b0b0b", "#fff"]
    parts = "".join(f'<div style="flex:{t.loc[k, "share_pct"]};background:{c};color:{i}">{t.loc[k, "share_pct"]:.1f}%</div>'
                    for k, c, i in zip(names, colors, inks))
    legend = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in zip(names.values(), colors))
    return (f'<figure class="chart"><div class="chart-head"><strong>Share of the 53,042 bookings in each group</strong>'
            f'<div class="legend">{legend}</div></div><div class="stack">{parts}</div></figure>')


def chart_timeline():
    steps = [("Booking made", "Lead time, dates, guests, room, meal, price", "known"),
             ("Confirmed", "Our prediction point. The waiting list ends here", "point"),
             ("Before arrival", "Changes, special requests, cancellation", "future"),
             ("Check-in", "Assigned room, parking, country corrected", "future"),
             ("Booking ends", "Reservation status and its date", "future")]
    body = "".join(f'<div class="{c}"><strong>{a}</strong><span>{b}</span></div>' for a, b, c in steps)
    return (f'<figure class="timeline"><div class="tl">{body}</div><div class="tl-key">'
            '<span class="known">Allowed as input</span><span class="future">Not known yet: using it is leakage</span></div></figure>')


CHARTS = {k[6:]: f for k, f in list(globals().items()) if k.startswith("chart_")}


# ---------------------------------------------------------------------------- the Markdown -> styled HTML

def next_tag(node):
    node = node.next_sibling
    while node is not None and getattr(node, "name", None) is None:
        node = node.next_sibling
    return node


def split_title(li):
    """'**Title.** text' -> ('Title', 'text') as HTML."""
    text = (li.p or li).decode_contents().strip()
    title, body = re.match(r"<strong>(.*?)</strong>\s*(.*)", text, re.S).groups()
    return title.rstrip("."), body


def boxes(tag, css):
    items = [split_title(li) for li in tag.find_all("li", recursive=False)]
    inner = "".join(f"<div><strong>{t}</strong><p>{b}</p></div>" for t, b in items)
    return f'<div class="{css}">{inner}</div>'


def apply_directive(soup, comment, name, value):
    def fragment(text):
        return BeautifulSoup(text, "html.parser")

    target = next_tag(comment)
    if name == "chart":
        comment.replace_with(fragment(CHARTS[value]()))
    elif name in ("cards", "flow", "steps"):
        target.replace_with(fragment(boxes(target, f"{name} n{value or ''}")))
        comment.extract()
    elif name == "kpis":
        cells = [[td.decode_contents() for td in tr.find_all("td")] for tr in target.tbody.find_all("tr")]
        target.replace_with(fragment('<div class="kpis">' + "".join(
            f"<div><strong>{v}</strong><span>{label}</span></div>" for v, label in cells) + "</div>"))
        comment.extract()
    elif name == "table":
        target["class"] = target.get("class", []) + [value]
        comment.extract()
    elif name == "end":  # only separates two lists in the .md
        comment.extract()
    elif name in ("figs", "side"):
        box = soup.new_tag("div", attrs={"class": f"{name} {value}"})
        comment.insert_before(box)
        for _ in range(2):  # two images, or one image and the block next to it
            box.append(next_tag(comment).extract())
        comment.extract()


def style_tables(soup):
    number = re.compile(r"^[−\-–+]?[\d.,]+\s*(%|s|days)?$")
    for table in soup.find_all("table"):
        rows = [tr.find_all("td") for tr in table.tbody.find_all("tr")]
        if len(rows) <= 12:
            table["class"] = table.get("class", []) + ["short"]  # never split over two pages
        if "confusion" in table.get("class", []):
            continue
        for column, head in enumerate(table.thead.find_all("th")):
            cells = [r[column] for r in rows]
            if head.get_text() != "#" and all(number.match(c.get_text().strip()) for c in cells):
                for cell in [head, *cells]:
                    cell["class"] = cell.get("class", []) + ["num"]
        for tr, cells in zip(table.tbody.find_all("tr"), rows):
            if len(rows) > 1 and "num" in cells[-1].get("class", []) and cells[0].strong:
                tr["class"] = ["best"]  # the selected model or setting
        for cell in table.find_all("td"):
            mark = cell.get_text()[:1]
            if mark in "✔✖🎯" and mark:
                css = {"✔": "yes", "✖": "no", "🎯": "target"}[mark]
                symbol = {"✔": "✓", "✖": "×", "🎯": ""}[mark]
                rest = html.escape(cell.get_text()[1:].strip())
                cell.clear()
                cell.append(BeautifulSoup(f'<span class="{css}">{symbol}{"target" if css == "target" else ""}</span> '
                                          f'{"" if css == "target" else rest}', "html.parser"))
        for cell in table.select(".matrix td:nth-of-type(2), table:not(.matrix) td:nth-of-type(1)"):
            for text in list(cell.find_all(string=True)):  # long column names may break inside a word
                text.replace_with(BeautifulSoup(re.sub(r"(?<=[a-z])(?=[A-Z])", "<wbr>", html.escape(text)), "html.parser"))


def build_html(pages):
    """pages: section title -> page number (empty on the first pass)."""
    source = SOURCE.read_text(encoding="utf-8")
    soup = BeautifulSoup(markdown.markdown(source, extensions=["tables", "sane_lists", "toc"]), "html.parser")

    for img in soup.find_all("img"):
        figure = soup.new_tag("figure", attrs={"class": "img"})
        caption = soup.new_tag("figcaption")
        caption.string = img["alt"]
        img["src"] = (DOCS / img["src"]).resolve().as_uri()
        img.parent.replace_with(figure)
        figure.append(img)
        figure.append(caption)

    toc = None
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        name, _, value = comment.strip().partition(":")
        if name == "toc":
            toc = comment
        else:
            apply_directive(soup, comment, name, value)
    style_tables(soup)

    for quote in soup.find_all("blockquote"):
        first = quote.strong.get_text().lower()
        quote["class"] = "good" if re.match("selected|decision|best", first) else "note"
    for p in soup.find_all("p"):
        if p.get_text().startswith("Code:"):
            p["class"] = "source"
        elif p.get_text().startswith(("(", "* ")) and p.parent.name != "div":
            p["class"] = "foot"
        elif next_tag(p) is not None and p.strong and p.contents[0] == p.strong and len(p.get_text()) < 110:
            p["class"] = "label"

    # Links: plain addresses become clickable
    for text in soup.find_all(string=re.compile(r"https://")):
        if text.parent.name not in ("a", "code"):
            text.replace_with(BeautifulSoup(re.sub(r"(https://\S+)", r'<a href="\1">\1</a>', html.escape(text)), "html.parser"))

    # Table of contents, with the page numbers of the first pass
    entries = "".join(
        f'<a class="{h.name}" href="#{h["id"]}"><span>{h.get_text()}</span><i></i><b>{pages.get(h.get_text(), "")}</b></a>'
        for h in soup.find_all(["h2", "h3"]))
    toc_html = BeautifulSoup(f'<section class="toc"><h1>Contents</h1><div>{entries}</div></section>', "html.parser")

    # Cover = everything before the contents
    cover = soup.new_tag("section", attrs={"class": "cover"})
    for node in list(soup.contents)[:list(soup.contents).index(toc)]:
        cover.append(node.extract())
    toc.replace_with(toc_html)
    soup.insert(0, cover)

    # "1. Title" -> number in a badge
    for h in soup.find_all("h2"):
        m = re.match(r"(\d+)\. (.*)", h.get_text())
        if m:
            h.clear()
            h.append(BeautifulSoup(f"<span>{m[1]}.</span> {html.escape(m[2])}", "html.parser"))
            if m[1] in FLOW_ON:
                h["class"] = "flow-on"
    css = (DOCS / "report.css").read_text(encoding="utf-8")
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CSE382 Final Project Report</title><style>{css}</style></head><body>{soup}</body></html>'


# ---------------------------------------------------------------------------- HTML -> PDF

def find_browser():
    names = ["google-chrome", "chrome", "chromium", "chromium-browser", "msedge"]
    folders = [os.environ.get(v, "") for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    paths = [shutil.which(n) for n in names]
    paths += [f"{f}/{p}" for f in folders if f for p in ("Google/Chrome/Application/chrome.exe",
                                                        "Microsoft/Edge/Application/msedge.exe")]
    paths.append("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    for path in paths:
        if path and Path(path).exists():
            return path
    sys.exit("Google Chrome, Chromium or Edge was not found.")


def print_pdf(page, folder):
    source, target = Path(folder) / "report.html", Path(folder) / "report.pdf"
    source.write_text(page, encoding="utf-8")
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    "--generate-pdf-document-outline", "--allow-file-access-from-files",
                    f"--user-data-dir={folder}/profile", f"--print-to-pdf={target}", source.as_uri()],
                   check=True, capture_output=True, timeout=120)
    return target


def page_numbers(pdf):
    """Section title -> page number, from the bookmarks Chrome wrote."""
    reader, pages = PdfReader(pdf), {}

    def walk(items):
        for item in items:
            if isinstance(item, list):
                walk(item)
            else:
                pages[re.sub(r"\s+", " ", item.title).strip()] = reader.get_destination_page_number(item) + 1
    walk(reader.outline)
    return pages, len(reader.pages)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        pages, _ = page_numbers(print_pdf(build_html({}), folder))
        final = print_pdf(build_html(pages), folder)  # same layout, now with the page numbers
        again, count = page_numbers(final)
        assert pages and pages == again, "the contents changed the layout"
        shutil.copy(final, PDF)
    print(f"Saved -> {PDF.relative_to(DOCS.parent)} ({count} pages)")
