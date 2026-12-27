"""Extract a large PDF into one JSON record per page, plus a quality report.

Usage: python extract_pdf.py input.pdf output_dir
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf


def sections_by_page(doc):
    """Map each page to every bookmarked section that has text on it."""
    toc = doc.get_toc()  # [level, title, page]
    sections, trail, i = {}, [], 0
    for page in range(1, doc.page_count + 1):
        # The section still open from the previous page may continue here.
        found = [" > ".join(trail)] if trail else []
        while i < len(toc) and toc[i][2] <= page:
            level, title, _ = toc[i]
            trail = trail[: level - 1] + [" ".join(title.split())]
            found.append(" > ".join(trail))
            i += 1
        sections[page] = found
    return sections


def extract(pdf_path, out_dir):
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    sections = sections_by_page(doc)
    pages = []
    for number, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)
        # Shrink the wide gaps that keep the page layout.
        text = "\n".join(re.sub(r" {3,}", "  ", l).strip() for l in text.splitlines()).strip()
        pages.append({
            "source": pdf_path.name,
            "page": number,
            "sections": sections[number],
            "characters": len(text),
            "text": text,
        })
    # Lines on more than 30% of pages are probably headers or footers.
    counts = Counter(
        line for p in pages for line in {l.strip() for l in p["text"].splitlines()} if line
    )
    report = {
        "source": pdf_path.name,
        "size_mb": round(pdf_path.stat().st_size / 1e6, 2),
        "pages": len(pages),
        "characters": sum(p["characters"] for p in pages),
        "words": sum(len(p["text"].split()) for p in pages),
        "bookmarks": len(doc.get_toc()),
        "nearly_empty_pages": [p["page"] for p in pages if p["characters"] < 100],
        "repeated_lines": [l for l, c in counts.most_common(10) if c > 2 and c > 0.3 * len(pages)],
    }
    with open(out_dir / f"{pdf_path.stem}_pages.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(out_dir / f"{pdf_path.stem}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
