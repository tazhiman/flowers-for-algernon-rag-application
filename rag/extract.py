"""Step 1: PDF -> dated diary entries.

The PDF is a scan with a text layer added by OCR. Page margins contain running
heads and slivers of the neighbouring page, so we use character coordinates to
keep only the main column. The story is a diary, so we split it on its own
boundaries (each dated entry) instead of at arbitrary positions.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

import pdfplumber

FIRST_PRINTED_PAGE = 285
OUTER_MARGIN = 100  # points

MONTHS = {"mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7}
MONTH_NAMES = {3: "March", 4: "April", 5: "May", 6: "June", 7: "July"}

REPORT = re.compile(r"^pro\w+ (?:riport|report|ript) (\w+)(?:-(.+))?$", re.I)
DATE = re.compile(r"^(mar[a-z]*|apr[a-z]*|may|june?|july?)\.? ?(\d{1,2})\b\s*", re.I)

# Scanner mistakes only. Charlie's own misspellings are part of the story.
OCR_FIXES = [
    (r"^(?:J5 )?r\. Strauss", "Mr. Strauss"),  # decorative first letter
    (r"\bMay J8\b", "May 18"),
    (r"\briport l-", "riport 1-"),
    (r"\bIII\b", "Ill"),
    (r"\b1m\b", "Im"),
    (r"\b(?:LO|1\.0)\.", "I.Q."),
    (r"\b1(?= (?:[a-z]|$))", "I"),
    (r"\b1$", "I"),
    (r"\b1aff\b", "laff"),
    (r"\bIjust\b", "I just"),
    (r"\bleming\b", "lerning"),
    (r"\bmyo[iI]d\b", "my old"),
    (r"\bw~at\b", "what"),
    (r" \.IJ$", ""),
    (r" [,.](?!\.\.)[^\s\w\"]\S*", ""),  # specks read as punctuation, e.g. " ,-:.1;:"
]


@dataclass
class Paragraph:
    text: str
    page: int  # page number printed in the book


@dataclass
class Entry:
    id: str  # "04-20", or "afterword"
    label: str  # "April 20"
    report: str  # "9"; empty for the afterword
    paragraphs: list[Paragraph] = field(default_factory=list)


def fix_ocr(line: str) -> str:
    for pattern, replacement in OCR_FIXES:
        line = re.sub(pattern, replacement, line)
    return line


def left_edge(page) -> float:
    """Find where the main column starts.

    That is the leftmost position where at least six words begin. Running heads
    start only three or four lines, and slivers of the facing page sit further out.
    """
    starts = Counter(round(w["x0"] / 3) for w in page.extract_words() if w["x0"] > OUTER_MARGIN)
    for position in sorted(starts):
        if starts[position] + starts[position + 1] >= 6:
            return position * 3
    return min(starts) * 3


def page_lines(page) -> tuple[float, list[dict]]:
    """Return the left edge of the main column and the lines inside it."""
    left = left_edge(page)
    column = page.filter(lambda o: o["object_type"] != "char" or o["x0"] > left - 6)
    return left, column.extract_text_lines(return_chars=False)


def parse_date(text: str) -> tuple[str, str] | None:
    match = DATE.match(text)
    if not match:
        return None
    month, day = MONTHS[match[1][:3].lower()], int(match[2])
    return f"{month:02d}-{day:02d}", f"{MONTH_NAMES[month]} {day}"


def join(previous: str, line: str) -> str:
    """Append a line, undoing end-of-line hyphenation."""
    if re.search(r"\w[\u00ad\u00b7]$", previous):
        return previous[:-1] + line
    return f"{previous} {line}"


def extract_entries(pdf_path) -> list[Entry]:
    entries: list[Entry] = []
    report = ""

    with pdfplumber.open(pdf_path) as pdf:
        for index, page in enumerate(pdf.pages):
            printed = FIRST_PRINTED_PAGE + index
            left, lines = page_lines(page)
            for line in lines:
                text = fix_ocr(line["text"].strip())
                indent = line["x0"] - left
                in_story = bool(entries) and entries[-1].id != "afterword"

                heading = REPORT.match(text) if indent > 60 else None
                if heading:
                    report = heading[1]
                    if not heading[2]:
                        continue  # the date is on the next line
                    text = heading[2]

                if in_story and text == "000":  # ornament after the last line
                    entries.append(Entry("afterword", "Afterword", ""))
                    continue

                if (heading or in_story) and (heading or indent < 10):
                    date = parse_date(text)
                    if date:
                        entries.append(Entry(*date, report))
                        text = "" if heading else DATE.sub("", text, count=1)
                        if text:
                            entries[-1].paragraphs.append(Paragraph(text, printed))
                        continue

                if not entries or not re.search(r"[A-Za-z]{2}", text):
                    continue  # title page matter, or specks on the scan

                paragraphs = entries[-1].paragraphs
                if indent > 15 or not paragraphs:
                    paragraphs.append(Paragraph(text, printed))
                else:
                    paragraphs[-1].text = join(paragraphs[-1].text, text)

    return entries
