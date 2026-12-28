"""Build docs/milestone2_report.pdf from docs/milestone2_report.md.

Run from the project root (needs Google Chrome, Chromium or Edge):
    python -m pip install markdown beautifulsoup4 pypdf
    python docs/build_report.py

The .md file holds all the text. The PDF adds the page border, the figure and table numbers, the
table of contents and the lists of figures and tables. Marks in the .md file:
    *Table: text*                 under a table: its caption (images use their own text as the caption)
    <!-- contents -->             place of the table of contents and the two lists
    <!-- figs:2 -->               the next two images side by side
    <!-- diagram:caption -->      the next numbered list becomes a row of boxes
    <!-- chart:name:caption -->   a chart drawn here from the CSV files in outputs/
    <!-- table:name -->           a CSS class for the next table
    <!-- end -->                  ends a list, when another list follows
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
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, NameObject

DOCS = Path(__file__).resolve().parent
OUTPUTS = DOCS.parent / "outputs"
SOURCE = DOCS / "milestone2_report.md"
PDF = DOCS / "milestone2_report.pdf"

FLOW_ON = ("9", "11")  # short sections: they do not start on a new page
BORDER = 31  # points between the edge of the paper and the black page border

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost",
         "RandomForest": "Random Forest", "kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}


# ---------------------------------------------------------------------------- charts (from the CSV files)

def bars(rows, series, fmt):
    """Horizontal bars. rows: [(name, [value of each series])], series: [(name, color)]."""
    top = max(v for _, values in rows for v in values)
    legend = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in series)
    body = ""
    for name, values in rows:
        lines = "".join(
            f'<div class="bar"><b style="width:{v / top * 86:.1f}%;background:{c}"></b><em>{fmt.format(v)}</em></div>'
            for v, (_, c) in zip(values, series))
        body += f'<div class="row"><div class="name">{name}</div><div class="plot">{lines}</div></div>'
    return f'<div class="chart"><div class="legend">{legend}</div>{body}</div>'


def chart_reg_mae():
    t = pd.read_csv(OUTPUTS / "regression_tuning.csv")
    return bars([(NAMES.get(r.model, r.model), [r.baseline_cv_mae, r.tuned_cv_mae]) for r in t.itertuples()],
                [("baseline", GRAY), ("tuned", BLUE)], "{:.2f}")


def chart_clf_f1():
    base = pd.read_csv(OUTPUTS / "tables" / "classification_baseline_cv.csv").set_index("model")["f1"]
    tuned = pd.read_csv(OUTPUTS / "tables" / "classification_tuned_cv.csv").set_index("model")["f1"]
    return bars([(NAMES[m], [base[m], tuned[m]]) for m in base.index], [("baseline", GRAY), ("tuned", BLUE)], "{:.3f}")


def chart_clf_repr():
    t = pd.read_csv(OUTPUTS / "tables" / "classification_pca_lda_cv.csv").pivot(
        index="model", columns="features", values="f1")
    return bars([(NAMES[m], [t.loc[m, c] for c in ("original", "pca", "lda")]) for m in t.index],
                [("original (58 columns)", BLUE), ("PCA (25)", ORANGE), ("LDA (1)", AQUA)], "{:.3f}")


def chart_clu_sil():
    t = pd.read_csv(OUTPUTS / "tables" / "clustering_baseline_vs_tuned.csv").pivot(
        index="algorithm", columns="stage", values="silhouette")
    return bars([(NAMES[m], [t.loc[m, "baseline"], t.loc[m, "tuned"]]) for m in ("kmeans", "agglomerative", "dbscan")],
                [("untuned", GRAY), ("tuned", BLUE)], "{:.3f}")


def chart_timeline():
    steps = [("Booking made", "Lead time, dates, guests, room, meal, price", "allowed"),
             ("Confirmed", "Our prediction point. The waiting list ends here", "allowed"),
             ("Before arrival", "Changes, special requests, cancellation", "leakage"),
             ("Check-in", "Assigned room, parking, country corrected", "leakage"),
             ("Booking ends", "Reservation status and its date", "leakage")]
    return row_of_boxes([(a, f"{b}<em>{c}</em>") for a, b, c in steps], "timeline")


CHARTS = {k[6:]: f for k, f in list(globals().items()) if k.startswith("chart_")}


# ---------------------------------------------------------------------------- the Markdown -> styled HTML

def next_tag(node):
    node = node.next_sibling
    while node is not None and getattr(node, "name", None) is None:
        node = node.next_sibling
    return node


def parse(text):
    return BeautifulSoup(text, "html.parser")


def row_of_boxes(items, css=""):
    return f'<div class="diagram {css}">' + "".join(f"<div><strong>{t}</strong><p>{b}</p></div>" for t, b in items) + "</div>"


def figure(content, caption):
    return parse(f'<figure>{content}<figcaption>{html.escape(caption)}</figcaption></figure>')


def apply_directive(soup, comment):
    name, _, value = comment.strip().partition(":")
    target = next_tag(comment)
    if name == "chart":
        chart, _, caption = value.partition(":")
        comment.replace_with(figure(CHARTS[chart](), caption))
    elif name == "diagram":  # "1. **Title.** text" -> one box
        items = [re.match(r"<strong>(.*?)\.?</strong>\s*(.*)", (li.p or li).decode_contents().strip(), re.S).groups()
                 for li in target.find_all("li", recursive=False)]
        target.replace_with(figure(row_of_boxes(items), value))
        comment.extract()
    elif name == "table":
        target["class"] = [value]
        comment.extract()
    elif name == "figs":
        box = soup.new_tag("div", attrs={"class": "figs"})
        comment.insert_before(box)
        for _ in range(int(value)):
            box.append(next_tag(comment).extract())
        comment.extract()
    elif name == "end":
        comment.extract()


def style_tables(soup):
    for text in soup.find_all(string=re.compile("[✔✖🎯]")):  # plain signs instead of the emoji of the .md
        text.replace_with(re.sub("🎯 ?", "", text.replace("✔", "✓").replace("✖", "✗")))
    for table in soup.find_all("table"):
        rows = [tr.find_all("td") for tr in table.tbody.find_all("tr")]
        if len(rows) <= 12:
            table["class"] = table.get("class", []) + ["short"]  # never split over two pages
        for column in range(1, len(rows[0])):
            if max(len(r[column].get_text()) for r in rows) > 45:  # long text is easier to read from the left
                for r in rows:
                    r[column]["class"] = ["text"]
        for cell in table.select("td:nth-of-type(-n+2)"):
            for text in list(cell.find_all(string=True)):  # long column names may break inside a word
                if not text.find_parent("code"):
                    text.replace_with(parse(re.sub(r"(?<=[a-z])(?=[A-Z])", "<wbr>", html.escape(text))))


def number_captions(soup):
    """Number every figure and table. Returns the entries of the two lists."""
    figures, tables = [], []
    for n, caption in enumerate(soup.find_all("figcaption"), 1):
        caption.insert(0, f"Figure {n}: ")
        caption["id"] = f"figure-{n}"
        figures.append((caption["id"], caption.get_text(), "entry"))
    captions = [p for p in soup.find_all("p") if p.get_text().startswith("Table: ")]
    for n, p in enumerate(captions, 1):
        text = re.sub("^Table: ", f"Table {n}: ", p.em.decode_contents())
        block = soup.new_tag("div", attrs={"class": "table", "id": f"table-{n}"})
        table = p.find_previous_sibling()
        assert table.name == "table", f"no table above the caption: {text}"
        table.insert_before(block)
        block.append(table.extract())
        block.append(parse(f'<p class="caption">{text}</p>'))
        if "short" in table.get("class", []):
            block["class"] = "table short"
        p.extract()
        tables.append((block["id"], parse(text).get_text(), "entry"))
    return figures, tables


def build_cover(soup):
    """Everything before the abstract: the repository link, the titles, then one line per member."""
    cover = soup.new_tag("section", attrs={"class": "cover"})
    for node in list(soup.h2.previous_siblings)[::-1]:
        cover.append(node.extract())
    cover.h1.extract()
    members = [tr.find_all("td") for tr in cover.table.tbody.find_all("tr")]
    cover.table.replace_with(parse('<div class="members">' + "".join(
        f"<p>{name.get_text()} {student_id.get_text().lower()}</p>" for name, student_id, *_ in members) + "</div>"))
    return cover


def build_html(pages):
    """pages: element id -> page number (empty on the first pass)."""
    source = SOURCE.read_text(encoding="utf-8")
    soup = parse(markdown.markdown(source, extensions=["tables", "sane_lists", "toc"]))

    for img in soup.find_all("img"):
        img["src"] = (DOCS / img["src"]).resolve().as_uri()
        if img.find_previous("h2") is None:  # the logo on the cover: no figure number
            img.parent["class"] = "logo"
            continue
        caption = img["alt"]
        img.parent.replace_with(figure(str(img), caption))
    contents = None
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if comment.strip() == "contents":
            contents = comment
        else:
            apply_directive(soup, comment)
    style_tables(soup)
    for quote in soup.find_all("blockquote"):
        quote.unwrap()
    for p in soup.find_all("p"):
        if p.get_text().startswith(("Code:", "(", "src/")):
            p["class"] = "source"  # paths and commands: not stretched to the full width
    for text in soup.find_all(string=re.compile(r"https://")):  # plain addresses become clickable
        if text.parent.name not in ("a", "code"):
            text.replace_with(parse(re.sub(r"(https://\S+)", r'<a href="\1">\1</a>', html.escape(text))))
    cover = build_cover(soup)
    figures, tables = number_captions(soup)

    headings = [(h["id"], h.get_text(), h.name) for h in contents.find_all_next(["h2", "h3"])]
    lists = ""
    for title, entries in (("Table of Contents", headings), ("List of Figures", figures), ("List of Tables", tables)):
        lines = "".join(f'<a class="{css}" href="#{key}"><span>{html.escape(text)}</span><i></i><b>{pages.get(key, "")}</b></a>'
                        for key, text, css in entries)
        lists += f'<section class="contents"><h1>{title}</h1>{lines}</section>'
    contents.replace_with(parse(lists))
    soup.insert(0, cover)
    for h in soup.find_all("h2"):
        if h.get_text().split(".")[0] in FLOW_ON:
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
    """Element id -> page number, from the links of the contents."""
    reader = PdfReader(pdf)
    pages = {name.lstrip("/"): reader.get_destination_page_number(target) + 1
             for name, target in reader.named_destinations.items()}
    return pages, len(reader.pages)


def add_border(source, target):
    """Draw the black border on every page."""
    writer = PdfWriter(clone_from=source)
    for page in writer.pages:
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        border = DecodedStreamObject()
        border.set_data(f"q 0 G 0.75 w {BORDER} {BORDER} {width - 2 * BORDER} {height - 2 * BORDER} re S Q\n".encode())
        contents = page[NameObject("/Contents")]
        old = contents if isinstance(contents, list) else [page.raw_get("/Contents")]
        page[NameObject("/Contents")] = ArrayObject([writer._add_object(border), *old])
    writer.write(target)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        pages, _ = page_numbers(print_pdf(build_html({}), folder))
        final = print_pdf(build_html(pages), folder)  # same layout, now with the page numbers
        again, count = page_numbers(final)
        assert pages and pages == again, "the page numbers changed the layout"
        add_border(final, PDF)
    print(f"Saved -> {PDF.relative_to(DOCS.parent)} ({count} pages)")
