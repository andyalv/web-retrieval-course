"""Summarize and inspect Markdown from a local file or an HTTP(S) URL.

The parse command prints an English summary of structural blocks and
inline matches. It recognizes ATX headings, one paragraph per ordinary
text line, ordered and unordered lists with indentation-based nesting,
block quotes, fenced code blocks, thematic breaks, and pipe tables.

A separate regex scan finds bold, italic, bold italic, strikethrough,
links, images, inline code, and references outside fenced code blocks.
Verbose mode adds JSON with the blocks and matches, including source
line numbers or inclusive line ranges.

This parser supports a subset of Markdown and does not render HTML.

Usage:
    python parser_markdown.py parse file.md
    python parser_markdown.py parse -v file.md
    python parser_markdown.py parse https://example.com/document.md --verbose

The verbose aliases -v, -verbose, and --verbose can appear before or
after the source.
"""

import argparse
import json
import re
from collections import Counter
from urllib.parse import urlparse
import requests
from pathlib import Path


INLINE_LABELS = {
    "bold": "Bold",
    "italic": "Italic",
    "strikethrough": "Strikethrough",
    "bold_italic": "Bold + italic",
    "link": "Links",
    "image": "Images",
    "inline_code": "Inline code",
    "reference": "References",
}

# Alternatives run in order at each position. A match consumes its entire
# span, so inline code protects its contents and images are counted once.
# Named groups identify the style and capture its fields.
INLINE_PATTERN = re.compile(
    # Example: [docs]: https://example.com defines the reference docs.
    r"(?P<definition>^ {0,3}\[(?P<definition_id>[^\]\n]+)\]:[^\S\n]*(?P<target>[^\s][^\n]*))"
    # Example: \* matches an escaped asterisk and skips it as a style marker.
    r"|(?P<escape>\\[^\w\s])"
    # Example: `print()` captures print() between matching backtick runs.
    r"|(?P<inline_code>(?<!`)(?P<ticks>`+)(?!`)(?P<code>.+?)(?<!`)(?P=ticks)(?!`))"
    # Example: ![Logo](logo.png) captures Logo and logo.png.
    r"|(?P<image>!\[(?P<alt>[^\]\n]*)\]\((?P<image_url>[^)\n]+)\))"
    # Example: [Docs](https://example.com) captures the label and URL.
    r"|(?P<link>\[(?P<label>[^\]\n]+)\]\((?P<link_url>[^)\n]+)\))"
    # Examples: [Docs][docs], ![Logo][logo], and [^note] reference IDs.
    r"|(?P<reference>!?\[(?P<reference_label>[^\]\n]*)\]\[(?P<reference_id>[^\]\n]*)\]|\[\^(?P<footnote>[^\]\n]+)\])"
    # Examples: ***both*** and ___both___ capture bold italic text.
    r"|(?P<bold_italic>(?<![*_])(?P<triple>\*\*\*|___)(?![*_])(?P<combined>\S(?:.*?\S)?)(?P=triple)(?![*_]))"
    # Examples: **bold** and __bold__ capture bold text.
    r"|(?P<bold>(?<![*_])(?P<double>\*\*|__)(?![*_])(?P<strong>\S(?:.*?\S)?)(?P=double)(?![*_]))"
    # Examples: *italic* and _italic_ capture italic text.
    r"|(?P<italic>(?<![*_])(?P<single>\*|_)(?![*_])(?P<emphasis>\S(?:.*?\S)?)(?P=single)(?![*_]))"
    # Example: ~~removed~~ captures strikethrough text.
    r"|(?P<strikethrough>~~(?P<strike>\S(?:.*?\S)?)~~)",
    re.MULTILINE,
)

def find_inline_elements(
    content: str, *, code_ranges: tuple[tuple[int, int], ...] = ()
) -> dict[str, list[dict]]:
    """Scan Markdown text with regex and group matches by style."""
    matches = {kind: [] for kind in INLINE_LABELS}
    number = 1
    previous_offset = 0
    ranges = iter(code_ranges)
    code_range = next(ranges, None)
    content_groups = {
        "bold": "strong",
        "italic": "emphasis",
        "bold_italic": "combined",
        "strikethrough": "strike",
        "inline_code": "code",
    }
    # Count newlines between successive matches to find their source lines.
    # The code ranges are sorted because the block parser emits them in order.
    for match in INLINE_PATTERN.finditer(content):
        number += content.count("\n", previous_offset, match.start())
        previous_offset = match.start()
        while code_range is not None and number > code_range[1]:
            code_range = next(ranges, None)
        if code_range is not None and number >= code_range[0]:
            continue

        kind = match.lastgroup
        if kind == "escape":
            continue
        entry = {"lines": str(number)}
        if kind == "definition":
            matches["reference"].append({
                **entry, "kind": "definition",
                "id": match["definition_id"], "target": match["target"],
            })
            continue
        if kind in content_groups:
            entry["content"] = match[content_groups[kind]]
        elif kind == "link":
            entry.update(text=match["label"], url=match["link_url"])
        elif kind == "image":
            entry.update(alt=match["alt"], url=match["image_url"])
        elif match["footnote"] is not None:
            entry.update(kind="footnote", id=match["footnote"])
        else:
            entry.update(
                kind="image" if match[0].startswith("!") else "link",
                text=match["reference_label"],
                id=match["reference_id"] or match["reference_label"],
            )
        matches[kind].append(entry)
    return matches


def split_table_cells(line: str) -> list[str] | None:
    """Split a pipe row, preserving escaped pipes inside cells."""
    row = line.strip()
    # The first alternative consumes escapes. Only unescaped pipes are captured.
    # Example: A\|B | C has one column separator; the first pipe is escaped.
    pipes = [match.start() for match in re.finditer(r"\\.|(\|)", row)
             if match.group(1)]
    if not pipes:
        return None

    # Add virtual boundaries for rows without outer pipes. Remove a virtual
    # boundary when a real pipe already marks that edge.
    boundaries = [-1, *pipes, len(row)]
    if pipes[0] == 0:
        boundaries.pop(0)
    if pipes[-1] == len(row) - 1:
        boundaries.pop()
    return [
        row[start + 1:end].strip()
        for start, end in zip(boundaries, boundaries[1:])
    ] or None


def parse_markdown(source: Path | str) -> list[dict]:
    """Read a Markdown source and return its structural blocks."""
    return parse_blocks(get_markdown_content(source))


# Examples: ```python and ~~~ open fenced code blocks.
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
# Example: > Quoted text captures Quoted text.
QUOTE = re.compile(r"^ {0,3}>[ \t]?(.*)$")
# Examples: ---, * * *, and ___ mark thematic breaks.
SEPARATOR = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
# Examples: - Item, 1. Item, and 2) Item capture the marker and item text.
LIST_ITEM = re.compile(r"^([ \t]*)([-+*]|\d{1,9}[.)])[ \t]+(.*)$")
# Example: ### Details captures the three hashes and title Details.
HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*)|[ \t]*)$")
# Examples: --- (default), :--- (left), ---: (right), and :---: (center).
TABLE_DELIMITER = re.compile(r":?-+:?")
TABLE_BOUNDARIES = (FENCE, QUOTE, SEPARATOR, LIST_ITEM, HEADING)


def read_code(lines, start, opening):
    marker, language = opening.groups()
    # Example: a fence opened with three backticks can close with three or more.
    closing = re.compile(rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}[ \t]*$")
    end = start + 1
    while end < len(lines) and not closing.fullmatch(lines[end]):
        end += 1
    block = {
        "type": "code",
        "language": language.strip(),
        "content": "\n".join(lines[start + 1:end]),
    }
    # Include the closing fence in the span when it exists.
    return block, min(end + 1, len(lines))


def read_quote(lines, start):
    content = []
    end = start
    while end < len(lines) and (match := QUOTE.match(lines[end])):
        content.append(match[1])
        end += 1
    return {"type": "quote", "content": "\n".join(content)}, end


def list_type(marker):
    return "unordered_list" if marker in ("-", "+", "*") else "ordered_list"


def read_list(lines, start, opening):
    base_indent = len(opening[1].expandtabs(4))
    kind = list_type(opening[2])
    indents = [base_indent]
    items = []
    end = start

    while end < len(lines):
        match = LIST_ITEM.match(lines[end])
        if not match or SEPARATOR.match(lines[end]):
            break
        indent = len(match[1].expandtabs(4))
        item_kind = list_type(match[2])
        if indent < base_indent or (indent == base_indent and item_kind != kind):
            break

        # Each indentation on the stack represents one active nesting level.
        while indent < indents[-1]:
            indents.pop()
        if indent > indents[-1]:
            indents.append(indent)
        items.append({"level": len(indents) - 1, "type": item_kind, "content": match[3]})
        end += 1

    return {"type": kind, "elements": items}, end


def table_cells(line):
    # A new block marker ends a table even when the line contains a pipe.
    if any(pattern.match(line) for pattern in TABLE_BOUNDARIES):
        return None
    return split_table_cells(line)


def read_table(lines, start):
    # A single line of pipe-separated text is only a table if the next
    # line supplies one valid delimiter per header cell.
    headers = split_table_cells(lines[start])
    if not headers or start + 1 >= len(lines):
        return None
    delimiters = table_cells(lines[start + 1])
    if not delimiters or len(headers) != len(delimiters):
        return None
    if not all(TABLE_DELIMITER.fullmatch(cell) for cell in delimiters):
        return None

    alignment_by_colons = {
        (True, True): "center",
        (True, False): "left",
        (False, True): "right",
        (False, False): None,
    }
    alignments = [
        alignment_by_colons[cell.startswith(":"), cell.endswith(":")]
        for cell in delimiters
    ]

    rows = []
    width = len(headers)
    end = start + 2
    while end < len(lines) and (cells := table_cells(lines[end])):
        # Pad missing cells and ignore cells past the header width.
        rows.append((cells + [""] * max(0, width - len(cells)))[:width])
        end += 1
    return {"type": "table", "headers": headers, "alignments": alignments, "rows": rows}, end


def read_block(lines, start):
    """Read one block and return it with the index of the first unused line."""
    line = lines[start]
    if opening := FENCE.match(line):
        return read_code(lines, start, opening)
    if QUOTE.match(line):
        return read_quote(lines, start)
    # A thematic break takes priority over a list item, as in "- - -".
    if SEPARATOR.match(line):
        return {"type": "separator"}, start + 1
    if opening := LIST_ITEM.match(line):
        return read_list(lines, start, opening)
    if heading := HEADING.match(line):
        return {
            "type": "heading",
            "level": len(heading[1]),
            "content": heading[2] or "",
        }, start + 1
    if table := read_table(lines, start):
        return table
    return {"type": "paragraph", "content": line}, start + 1


def parse_blocks(content: str) -> list[dict]:
    """Skip blank lines and read one complete block at a time."""
    lines = content.splitlines()
    blocks = []
    start = 0

    while start < len(lines):
        if not lines[start].strip():
            start += 1
            continue

        block, end = read_block(lines, start)
        # start is zero-based and end is exclusive, so end is also the
        # one-based number of the last line consumed.
        first_line = start + 1
        block["lines"] = str(first_line) if first_line == end else f"{first_line}-{end}"
        blocks.append(block)
        start = end

    return blocks


def get_markdown_content(source: Path | str) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    else:
        response = requests.get(source, timeout=10)
        response.raise_for_status()
        return response.text


def print_summary(blocks: list[dict], inline_elements: dict[str, list[dict]]) -> None:
    counts = Counter(block["type"] for block in blocks)
    headings = Counter(block["level"] for block in blocks if block["type"] == "heading")
    list_items = sum(
        len(block["elements"])
        for block in blocks
        if block["type"] in ("ordered_list", "unordered_list")
    )
    print("Document summary")
    print("  Structure")
    print(f"    Total blocks: {len(blocks)}")
    print(f"    Headings: {counts['heading']}")
    for level, count in sorted(headings.items()):
        print(f"      H{level}: {count}")
    print(f"    Paragraphs: {counts['paragraph']}")
    print(f"    Lists: {counts['ordered_list'] + counts['unordered_list']} ({list_items} items)")
    print(f"    Code blocks: {counts['code']}")
    print(f"    Quotes: {counts['quote']}")
    print(f"    Tables: {counts['table']}")
    print(f"    Separators: {counts['separator']}")
    print("  Inline elements")
    for kind, label in INLINE_LABELS.items():
        print(f"    {label}: {len(inline_elements.get(kind, []))}")


def main():
    parser = argparse.ArgumentParser(
        description="Simple hand-made markdown parser (no libraries)"
    )

    # Register commands
    subparsers = parser.add_subparsers(dest="command")

    # PARSE command
    parse_parser = subparsers.add_parser(
        "parse",
        help="Process a file or valid URL (markdown content)"
    )
    parse_parser.add_argument(
        "source",
        type=validate_source,
        help="Path of file or valid URL (markdown content)"
    )

    parse_parser.add_argument(
        "-v", "-verbose", "--verbose", action="store_true",
        help="Show all structural blocks and inline matches after the summary",
    )

    args = parser.parse_args()

    if args.command == "parse":
        content = get_markdown_content(args.source)
        blocks = parse_blocks(content)
        code_ranges = tuple(
            tuple(map(int, block["lines"].split("-", 1))) if "-" in block["lines"]
            else (int(block["lines"]), int(block["lines"]))
            for block in blocks if block["type"] == "code"
        )
        inline_elements = find_inline_elements(content, code_ranges=code_ranges)
        print_summary(blocks, inline_elements)
        if args.verbose:
            print()
            print(json.dumps(
                {"blocks": blocks, "inline_elements": inline_elements},
                ensure_ascii=False,
                indent=2,
            ))

def validate_source(value) -> Path | str:
    parsed = urlparse(value)

    if parsed.scheme or parsed.netloc:
        return validate_url(value)

    return validate_path(value)

def validate_url(value) -> str:
    parsed = urlparse(value)

    if not parsed.scheme in ("http", "https") and parsed.hostname:
        raise argparse.ArgumentTypeError(
            f"Invalid URL: {value}"
        )

    try:
        response = requests.head(
            value,
            timeout=5,
            allow_redirects=True
        )
        response.raise_for_status()
        return value
    except requests.RequestException:
        raise argparse.ArgumentTypeError(
            f"URL not reachable: {value}"
        )

def validate_path(value) -> Path:
    path = Path(value)

    if path.is_file():
        return path

    raise argparse.ArgumentTypeError(
        f"File not found {value}"
    )

if __name__ == "__main__":
    main()