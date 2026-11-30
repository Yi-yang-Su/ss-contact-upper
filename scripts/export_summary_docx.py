#!/usr/bin/env python3
"""Convert the benchmark Markdown summaries to formatted Word documents."""

from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path


def inline(value: str) -> str:
    value = html.escape(value, quote=False)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", value)


def markdown_to_html(text: str, title: str) -> str:
    lines = text.splitlines()
    out = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<style>body,h1,h2,h3,h4,h5,h6,table,th,td,p,li,code{font-family:'Noto Sans CJK SC';font-size:10pt}"
        "h1{font-size:20pt}h2{font-size:15pt;margin-top:18pt}h3{font-size:12pt}"
        "table{border-collapse:collapse;width:100%;margin:6pt 0 12pt}"
        "th,td{border:1px solid #888;padding:3px 5px;vertical-align:top}"
        "th{background:#e8eef7}"
        "li{margin:2pt 0}</style></head><body>",
        f"<h1>{inline(title)}</h1>",
    ]
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            out.append("<p>" + " ".join(inline(x) for x in paragraph) + "</p>")
            paragraph.clear()

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush_paragraph()
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", lines[i + 1]):
            flush_paragraph()
            out.append("<table>")
            row_index = 0
            while i < len(lines) and lines[i].startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", x) for x in cells):
                    tag = "th" if row_index == 0 else "td"
                    out.append("<tr>" + "".join(f"<{tag}>{inline(x)}</{tag}>" for x in cells) + "</tr>")
                    row_index += 1
                i += 1
            out.append("</table>")
            continue
        if line.startswith("- "):
            flush_paragraph()
            out.append("<ul>")
            while i < len(lines) and lines[i].startswith("- "):
                out.append(f"<li>{inline(lines[i][2:])}</li>")
                i += 1
            out.append("</ul>")
            continue
        paragraph.append(line)
        i += 1
    flush_paragraph()
    out.append("</body></html>")
    return "\n".join(out)


def convert(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="summary_docx_") as temp_dir:
        html_path = Path(temp_dir) / f"{source.stem}.html"
        html_path.write_text(markdown_to_html(source.read_text(encoding="utf-8"), source.stem), encoding="utf-8")
        subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "docx:Office Open XML Text", "--outdir", temp_dir, str(html_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        generated = Path(temp_dir) / f"{source.stem}.docx"
        if not generated.exists():
            candidates = sorted(Path(temp_dir).glob("*.docx"))
            if candidates:
                generated = candidates[0]
        if not generated.exists():
            raise RuntimeError(f"LibreOffice did not create {generated}")
        result = output_dir / generated.name
        shutil.copyfile(generated, result)
        return result


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    summary_dir = root / "benchmark_summary_files"
    for source in sorted(summary_dir.glob("*.md")):
        print(f"Wrote {convert(source, summary_dir)}")


if __name__ == "__main__":
    main()
