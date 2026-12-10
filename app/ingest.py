"""Extract the supplied edition into independently citable units of evidence."""

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from . import page_labels
from .build_cache import build_lock, file_digest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BOOK = DATA / "Machine_Learning_Essentials.pdf"
BUILD = ROOT / "build"
BOOK_SHA256 = "1613bbe44cb0b376edaa5b2c42a1e37170bd87b445a2199b453ab62b4a9d5bbd"
CAPTION = re.compile(r"^(Figure|Table) ((?:[1-9]|A)\.\d+\.\d+)\. ")
# Printed fraction bars and superscripts are drawings or positioned glyphs. These
# four transcriptions were checked against the rendered equations in this edition.
EQUATIONS = {
    11: ("Definition 2.2.1", "2.2.1", "P(hypothesis | evidence) = P(evidence | hypothesis) × P(hypothesis) / P(evidence)."),
    13: ("Definition 2.3.2", "2.3.1", "new weights = old weights − learning rate × gradient."),
    15: ("For a single feature", "3.1.1", "predicted value = intercept + weight × feature."),
    20: ("Sigmoid function.", "4.1.1", "sigmoid(z) = 1 / (1 + exp(-z))."),
}


def join_lines(lines):
    """Unwrap typeset words, retaining the hyphen in recognised compounds."""
    text = "\n".join(lines)
    text = re.sub(r"\b(high|low|long|short|gradient|self|least|decision|cross|real|two|mini)-\n", r"\1-", text, flags=re.I)
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)
    text = re.sub(r"–\n(?=\w)", "–", text)
    return re.sub(r"\s+", " ", text).strip()


def line_text(line):
    return "".join(span["text"] for span in line["spans"]).strip()


def block_text(block):
    return join_lines(line_text(line) for line in block["lines"])


def table_rows(blocks, layout, number):
    # This edition has horizontal rules but no grid of vertical lines. The
    # committed region map describes geometry; all values come from PDF glyphs.
    cuts, edges = layout["column_cuts"], layout["row_edges"]
    cells = [[[] for _ in range(len(cuts) + 1)] for _ in edges[1:]]
    for block in blocks:
        for line in block["lines"]:
            x, y = line["bbox"][:2]
            if not edges[0] <= y < edges[-1] or line["dir"][0] < 0.9:
                continue
            row, col = bisect_right(edges, y) - 1, bisect_right(cuts, x)
            cells[row][col].append((y, x, line_text(line)))

    def cell_text(fragments):
        # Justified text can produce several fragments on the same baseline.
        lines = []
        pending = []
        for y, x, text in sorted(fragments):
            if pending and y - pending[0][0] > 2.5:
                lines.append(" ".join(t for _, _, t in sorted(pending, key=lambda f: f[1])))
                pending = []
            pending.append((y, x, text))
        if pending:
            lines.append(" ".join(t for _, _, t in sorted(pending, key=lambda f: f[1])))
        return join_lines(lines)

    rows = [[cell_text(cell) for cell in row] for row in cells]
    if number == "5.3.1":
        # The top heading spans two columns; the left heading is rotated.
        rows[0] = ["Actual class", *["Predicted " + name.lower() for name in rows[0][1:]]]
    if number == "1.2.1":
        rows[0][1] = rows[0][1].replace("m2", "m²")
    if any(not cell for row in rows[1:] for cell in row):
        raise ValueError(f"Missing a data cell in Table {number}")
    return rows


def extract(book, output, figures, tables):
    sections = {}
    chapters = {}
    for level, title, page, dest in book.get_toc(simple=False):
        key = dest.get("nameddest", "")
        if key.startswith("section."):
            code = key.removeprefix("section.")
            sections[code] = f"{code} {title}"
        elif level == 1:
            code = key.split(".")[-1]
            chapters[page] = f"{code} {title}"

    chunks = []
    seen_assets = set()
    chapter = section = "Title page"
    for page_num, page in enumerate(book, 1):
        blocks = [b for b in page.get_text("dict")["blocks"] if "lines" in b]
        printed_page = page_labels.printed_page_label(page, blocks)
        regions = []
        entries = []
        for block in blocks:
            caption = block_text(block)
            match = CAPTION.match(caption)
            if not match:
                continue
            kind, number = match.groups()
            label = f"{kind} {number}"
            section_name = sections[number.rsplit(".", 1)[0]]
            chunk = {"id": f"{kind.lower()}-{number}", "type": kind.lower(),
                     "section": section_name, "label": label, "caption": caption}
            if kind == "Figure":
                record = figures[number]
                if record["page"] != page_num:
                    raise ValueError(f"{label} expected on PDF page {record['page']}")
                rect = pymupdf.Rect(record["bbox"])
                pixels = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect).tobytes("png")
                image = f"figure-{number}-{hashlib.sha256(pixels).hexdigest()[:16]}.png"
                (output / "figures" / image).write_bytes(pixels)
                chunk.update(text=caption + " " + record["description"], image=image)
                if "tree" in record:
                    chunk["tree"] = record["tree"]
                regions.append((rect.y0, block["bbox"][3] + 1))
            else:
                layout = tables[number]
                rows = table_rows(blocks, layout, number)
                chunk.update(rows=rows, text=caption + "\n" + "\n".join(" | ".join(r) for r in rows))
                regions.append((block["bbox"][1] - 1, layout["row_edges"][-1]))
            seen_assets.add(label)
            entries.append(chunk)

        if page_num <= 4:
            section = ["Title page", "Preface", "Contents", "Contents"][page_num - 1]
        if page_num in chapters:
            chapter = section = chapters[page_num]
        prose = []
        for block in blocks:
            y = block["bbox"][1]
            if not page_labels.BODY_TOP <= y < page_labels.BODY_BOTTOM or any(top <= y <= bottom for top, bottom in regions):
                continue
            text = block_text(block)
            if page_num <= 4:
                text = re.sub(r"(?:\.\s*){3,}", " ", text).replace("MachineLearning", "Machine Learning")
            if text:
                prose.append(text)

        i = 0
        while i < len(prose):
            text = prose[i]
            i += 1
            # Bookmark destinations can point to the previous page. Change
            # section only when we actually encounter the printed heading.
            code = text.split()[0]
            if sections.get(code) == text:
                section = text
                continue
            if text in ("Exercises", "Chapter Summary"):
                section = f"{chapter} — {text}"
                continue
            if text in (chapter, chapter.split(" ", 1)[-1], chapter.split(" ", 1)[0], section):
                continue
            kind = "text"
            if text.startswith("Worked Example:"):
                if i >= len(prose):
                    raise ValueError(f"Missing worked example on PDF page {page_num}")
                text += "\n" + prose[i]
                kind = "formula" if page_num != 44 else "text"
                i += 1
            elif page_num in EQUATIONS and text.startswith(EQUATIONS[page_num][0]):
                _, number, transcription = EQUATIONS[page_num]
                while i < len(prose) and f"({number})" not in prose[i]:
                    i += 1
                if i == len(prose):
                    raise ValueError(f"Could not locate Equation {number}")
                i += 1
                text += f"\nEquation {number}: {transcription}"
                kind = "formula"
            entries.append({"id": f"p{page_num}-{i}", "type": kind,
                            "section": section, "text": text, "label": ""})
        for chunk in entries:
            chunk.update(page=printed_page, pdf_page=page_num)
        chunks.extend(entries)
    expected = {f"Figure {k}" for k in figures} | {f"Table {k}" for k in tables}
    if seen_assets != expected or len(seen_assets) != 33:
        raise ValueError(f"Unexpected table/figure inventory: {sorted(expected ^ seen_assets)}")
    if {c["pdf_page"] for c in chunks} != set(range(1, 49)):
        raise ValueError("Extraction left a PDF page without searchable evidence")
    return chunks


def cached_chunks(build_dir, inputs):
    """A hit requires the original manifest and every crop to still be intact."""
    try:
        manifest = json.loads((build_dir / "extraction.json").read_text())
        if manifest["inputs"] != inputs:
            return None
        data = (build_dir / "chunks.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["chunks"]:
            return None
        chunks = json.loads(data)
        images = {c["image"] for c in chunks if c["type"] == "figure"}
        if images != set(manifest["images"]):
            return None
        for name in images:
            if Path(name).name != name or file_digest(build_dir / "figures" / name) != manifest["images"][name]:
                return None
        return chunks
    except (OSError, ValueError, KeyError, TypeError):
        return None


def build_chunks(pdf_path=BOOK, build_dir=BUILD):
    """Reuse verified extraction artifacts or publish a new extraction atomically."""
    pdf_path, build_dir = Path(pdf_path), Path(build_dir)
    with build_lock(build_dir):
        book_hash = file_digest(pdf_path)
        if book_hash != BOOK_SHA256:
            raise ValueError("This extractor needs the supplied Machine Learning Essentials PDF, first edition (2026).")
        figures_data = (DATA / "figures.json").read_bytes()
        tables_data = (DATA / "table_layout.json").read_bytes()
        inputs = {"book": book_hash, "figures": hashlib.sha256(figures_data).hexdigest(),
                  "tables": hashlib.sha256(tables_data).hexdigest(), "extractor": file_digest(Path(__file__)),
                  "page_labels": file_digest(Path(page_labels.__file__)),
                  "pymupdf": pymupdf.VersionBind}
        chunks = cached_chunks(build_dir, inputs)
        if chunks is not None:
            return chunks

        with TemporaryDirectory(dir=build_dir) as tmp, pymupdf.open(pdf_path) as book:
            staging = Path(tmp)
            (staging / "figures").mkdir()
            chunks = extract(book, staging, json.loads(figures_data), json.loads(tables_data))
            chunks_path = staging / "chunks.json"
            chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            images = {p.name: file_digest(p) for p in (staging / "figures").iterdir()}
            manifest = {"inputs": inputs, "chunks": file_digest(chunks_path), "images": images}
            (staging / "extraction.json").write_text(json.dumps(manifest), encoding="utf-8")
            (build_dir / "figures").mkdir(exist_ok=True)
            # Filenames contain a content hash. A live older index still sees its
            # original crops while the new manifest is being published.
            for name in images:
                (staging / "figures" / name).replace(build_dir / "figures" / name)
            chunks_path.replace(build_dir / "chunks.json")
            (staging / "extraction.json").replace(build_dir / "extraction.json")
    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=BOOK)
    parser.add_argument("--out", type=Path, default=BUILD)
    args = parser.parse_args()
    try:
        result = build_chunks(args.pdf, args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Book ingestion failed: {exc}\n")
    counts = Counter(c["type"] for c in result)
    print(f"Indexed {len(result)} chunks across 48 PDF pages: {dict(counts)}")
