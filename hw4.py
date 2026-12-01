"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


import math
from collections import Counter, defaultdict

from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag

_COMPANY_NAMES = set()

def _hw4_clean_text(node):
    """Normalize HTML whitespace without interpreting or reformatting values."""
    if isinstance(node, str):
        return re.sub(r"\s+", " ", node).strip()
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()

def _hw4_split_text(text, limit):
    """Keep numeric/name tokens intact whenever an ordinary word boundary exists."""
    text = text.strip()
    limit = max(1, int(limit))
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        yield text[:cut].strip()
        text = text[cut:].lstrip()
    if text:
        yield text

def _hw4_table_grid(table):
    rows = [row for row in table.find_all("tr")
            if row.find_parent("table") is table]
    grid = [{} for _ in rows]
    header_flags = []
    for r, row in enumerate(rows):
        cells = row.find_all(["th", "td"], recursive=False)
        header_flags.append(row.find_parent("thead") is not None)
        c = 0
        for cell in cells:
            while c in grid[r]:
                c += 1
            value = _hw4_clean_text(cell)
            try:
                colspan = min(100, max(1, int(cell.get("colspan", 1))))
                rowspan = min(len(rows) - r, max(1, int(cell.get("rowspan", 1))))
            except (ValueError, TypeError):
                colspan, rowspan = 1, 1
            for rr in range(r, r + rowspan):
                for cc in range(c, c + colspan):
                    grid[rr][cc] = value
            c += colspan
    if rows and not any(header_flags):
        # Common reports use a header row without an explicit <thead>.
        for i, row in enumerate(rows):
            cells = row.find_all(["th", "td"], recursive=False)
            if cells and all(cell.name == "th" for cell in cells):
                header_flags[i] = True
            elif i == 0 and cells and cells[0].name == "th" and len(cells) > 1:
                # A single row-label <th> is a data row, not a column header.
                if sum(cell.name == "th" for cell in cells) > 1:
                    header_flags[i] = True
                break
            else:
                if i == 0 and len(cells) > 1:
                    first = _hw4_clean_text(cells[0]).lower()
                    if first in {"", "metric", "item", "line item", "description", "indicator", "company"}:
                        header_flags[i] = True
                break
    return rows, grid, header_flags

def _hw4_emit_table_row(label, pairs, max_chars=400):
    """Repeat the row label when a wide row must be split across several lines."""
    prefix = label + " | " if label else ""
    if len(prefix) > max_chars // 2:
        # Very long prose labels are still retained, then values follow separately.
        yield from _hw4_split_text(label, max_chars)
        prefix = ""
    current = prefix
    for header, value in pairs:
        field = (header + ": " if header else "") + value
        separator = " | " if current != prefix else ""
        if len(current) + len(separator) + len(field) <= max_chars:
            current += separator + field
            continue
        if current != prefix:
            yield current
            current = prefix
        if len(prefix) + len(field) <= max_chars:
            current += field
            continue
        field_prefix = prefix + (header + ": " if header else "")
        if len(field_prefix) >= max_chars - 20:
            yield from _hw4_split_text(field_prefix.rstrip(), max_chars)
            field_prefix = ""
        for piece in _hw4_split_text(value, max_chars - len(field_prefix)):
            yield field_prefix + piece
    if current != prefix:
        yield current
    elif not pairs and label:
        yield from _hw4_split_text(label, max_chars)

def _hw4_document_metadata(file_name, soup):
    body = soup.body or soup
    first_heading = body.find("h1")
    company = _hw4_clean_text(first_heading) if first_heading else ""
    introductory = _hw4_clean_text(body)[:6500]
    # Company names come from the subject heading, never the research broker.
    company = re.sub(
        r"\s*\((?:[A-Z][A-Z0-9 .\-]{1,15}\s*:\s*)?[A-Z0-9.\-]{1,15}\)\s*$",
        "", company,
    ).strip()
    company = re.sub(r"\s*[—–|]\s*(?:annual report|earnings.*|FY\s*20\d{2}.*)$", "", company, flags=re.I).strip()
    if not company:
        title = soup.find("title")
        company = _hw4_clean_text(title) if title else "Unknown company"
    headline_text = " ".join(_hw4_clean_text(h) for h in body.find_all(["h1", "h2"], limit=3))
    # Earnings transcripts list research-firm analysts near the top. Determine
    # the document genre from its title before considering broker terminology.
    if re.search(r"\bearnings\s+(?:conference\s+)?call\b|\bearnings\s+conference\b", headline_text, re.I):
        doc_type = "earnings_call"
    elif re.search(r"\bFY\s*20\d{2}\s+(?:results|earnings)\s+review\b", headline_text, re.I):
        doc_type = "research_report"
    elif re.search(r"\bannual\s+report\b", headline_text, re.I):
        doc_type = "annual_report"
    elif re.search(r"\bequity\s+research\b", introductory[:700], re.I):
        doc_type = "research_report"
    elif re.search(r"\bearnings\s+(?:conference\s+)?call\b|\bearnings\s+conference\b", introductory[:700], re.I):
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"
    if doc_type == "research_report":
        year_patterns = [r"\bFY\s*(20\d{2})\s+(?:results|earnings)\s+review\b", r"\bFY\s*(20\d{2})\b"]
    elif doc_type == "earnings_call":
        year_patterns = [r"\bfull\s+year\s+(20\d{2})\b", r"\b(?:first|second|third|fourth)\s+quarter\s+(20\d{2})\b", r"\bFY\s*(20\d{2})\b"]
    else:
        year_patterns = [r"\bannual\s+report\s+(20\d{2})\b", r"\b(20\d{2})\s+annual\s+report\b", r"\bfiscal\s+year\s+(?:ended\s+)?(?:[A-Za-z]+\s+\d{1,2},?\s+)?(20\d{2})\b", r"\bFY\s*(20\d{2})\b"]
    fiscal_year = None
    for pattern in year_patterns:
        match = re.search(pattern, introductory, re.I)
        if match:
            fiscal_year = int(match.group(1))
            break
    if fiscal_year is None:
        match = re.search(r"\b(20\d{2})\b", introductory)
        fiscal_year = int(match.group(1)) if match else 0
    _COMPANY_NAMES.add(company)
    return {"source": file_name, "company": company,
            "fiscal_year": fiscal_year, "doc_type": doc_type}

_HW4_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "body", "caption", "center",
    "dd", "details", "div", "dl", "dt", "fieldset", "figcaption", "figure",
    "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr",
    "html", "li", "main", "nav", "ol", "p", "pre", "section", "summary",
    "table", "ul",
}

def _hw4_body_blocks(node):
    """Walk visible DOM text once, preserving order and table boundaries."""
    if isinstance(node, (Comment, Doctype)):
        return
    if isinstance(node, NavigableString):
        text = _hw4_clean_text(str(node))
        if text:
            yield ("text", text)
        return
    if not isinstance(node, Tag) or node.name in {"script", "style", "noscript", "head", "svg", "template"}:
        return
    if node.name == "table":
        caption = node.find("caption", recursive=False)
        yield ("table", (table_to_text(str(node)), _hw4_clean_text(caption) if caption else ""))
        return
    if node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
        text = _hw4_clean_text(node)
        if text:
            yield ("heading", (int(node.name[1]), text))
        return
    buffer = []
    for child in node.children:
        if isinstance(child, (Comment, Doctype)):
            continue
        if isinstance(child, NavigableString):
            buffer.append(str(child))
        elif isinstance(child, Tag):
            if child.name in {"script", "style", "noscript", "head", "svg", "template"}:
                continue
            if child.name == "br":
                buffer.append(" ")
            elif child.name in _HW4_BLOCK_TAGS or child.find(list(_HW4_BLOCK_TAGS)):
                text = _hw4_clean_text(" ".join(buffer))
                if text:
                    yield ("text", text)
                buffer = []
                yield from _hw4_body_blocks(child)
            else:
                buffer.append(child.get_text(" ", strip=False))
    text = _hw4_clean_text(" ".join(buffer))
    if text:
        yield ("text", text)

RETRIEVAL_OPTIONS = {
    "metadata_filter": True,
    "token_normalization": True,
    "field_boost": True,
    "comparison_balance": True,
    "abstention": True,
}

_HW4_LEGAL = {"inc", "incorporated", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}

_HW4_STOP = set("""a an the and or of for to in on at by from with as is are was were be been being
what which who how much many did does do has have had its their that this those these it than
company companies firm's firms report reports annual fiscal year fy ended ending end december
million millions billion billions usd us dollar dollars share shares respectively compared
according stated disclosed reported total amounted amount during under per between more less
would could can please tell give state financial results review latest full quarter fourth
held hold holds set sets target asked question net named name guide guided management
announce announced generate generated earn earned large spend spent""".split())

_HW4_ENTITY_NOISE = set("""what which who how where when why in at for from of to the a an
fy usd us million millions chief financial officer executive chairman independent auditor cfo ceo
board directors december january february march april may june july august september october
november annual report earnings conference call full year fourth quarter buy hold reduce
research rating shares share target price cash equivalents accounts revenue equity business
consolidated balance sheet statement finance capital expenditure fiscal""".split())

def _hw4_norm(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).replace("’", "'")).strip()

def _hw4_company_key(name):
    words = re.findall(r"[a-z0-9]+", _hw4_norm(name).lower())
    return " ".join(w for w in words if w not in _HW4_LEGAL)

def _hw4_words(text, normalize_tokens=True):
    if not normalize_tokens:
        return str(text).lower().split()
    normalized_text = re.sub(r"\b([a-z]+)'s\b", r"\1", _hw4_norm(text).lower())
    words = re.findall(r"[a-z]+|\d+(?:[,.]\d+)*", normalized_text)
    irregular = {"employees": "employee", "headcount": "employee", "staff": "employee", "workforce": "employee", "headquartered": "headquarter",
                 "headquarters": "headquarter", "receivables": "receivable", "borrowings": "borrowing",
                 "revenues": "revenue", "sales": "revenue", "repurchases": "repurchase",
                 "buyback": "repurchase", "buybacks": "repurchase", "program": "programme",
                 "forecast": "estimate", "forecasts": "estimate", "forecasted": "estimate", "estimates": "estimate",
                 "estimated": "estimate", "regions": "region", "segments": "segment",
                 "inventories": "inventory",
                 "auditors": "auditor", "audited": "audit", "liabilities": "liability", "assets": "asset",
                 "individual": "single", "client": "customer", "clients": "customer"}
    out = []
    for word in words:
        if word in _HW4_STOP:
            continue
        word = irregular.get(word, word)
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us")):
            word = word[:-1]
        out.append(word)
    return out

def _hw4_clean_entity(name):
    name = _hw4_norm(name).strip(" ,:;?!.()\"'")
    name = re.sub(r"(?:'s|s')$", "", name, flags=re.I)
    name = re.sub(r"\s+(?:Chief Financial Officer|Chief Executive Officer|CFO|CEO)$", "", name, flags=re.I)
    name = re.sub(r"^(?:the|of|for|from|between|and|or)\s+", "", name, flags=re.I)
    name = re.sub(r"\s+(?:FY\s*)?20\d{2}.*$", "", name, flags=re.I)
    return name.strip()

def _hw4_entity_candidates(question):
    """Extract maximal proper-name spans, including entities absent from the corpus.

    Maximal spans matter: an unknown 'Acme Robotics Systems' must never silently
    become the known 'Acme Robotics'. Relationships identify the broker to omit.
    """
    q = _hw4_norm(question)
    registry_keys = {_hw4_company_key(name) for name in globals().get("_COMPANY_NAMES", set())}
    pattern = r"(?<![\w])(?:[A-Z][A-Za-z0-9&.-]*)(?:\s+(?:[A-Z][A-Za-z0-9&.-]*|&|of|the)){1,6}"
    spans = []
    for match in re.finditer(pattern, q):
        value = _hw4_clean_entity(match.group())
        words = value.split()
        while (words and words[0].lower().strip(".,") in _HW4_ENTITY_NOISE
               and _hw4_company_key(" ".join(words)) not in registry_keys):
            words.pop(0)
        while words and (words[-1].lower().strip(".,") in {"fy", "usd", "us"}
                         or re.fullmatch(r"FY\s*\d{4}", words[-1], re.I)):
            words.pop()
        value = " ".join(words)
        meaningful = [w for w in re.findall(r"[A-Za-z]+", value.lower()) if w not in _HW4_ENTITY_NOISE and w not in _HW4_LEGAL]
        if meaningful and len(value.split()) >= 2:
            spans.append((match.start(), match.end(), value))
    # Possessive subjects also support a single-word company or lower-case
    # wording. Bound the name at question verbs/prepositions, not a fixed list
    # of companies. Keep the longest containing name to avoid prefix matches.
    syntactic = defaultdict(list)
    for match in re.finditer(
        r"(?=\b(?:was|were|is|are|did|does|for|of)\s+([A-Za-z][A-Za-z0-9&. -]{1,70}?)(?:'s\b|'))", q, re.I
    ):
        value = _hw4_clean_entity(match.group(1))
        if value and not any(abs(match.end(1) - b) <= 2 for _, b, _ in spans):
            syntactic[match.end(1)].append((match.start(1), match.end(1), value))
    for options in syntactic.values():
        exact = [x for x in options if _hw4_company_key(x[2]) in registry_keys]
        spans.append(min(exact or options, key=lambda x: len(x[2])))
    for match in re.finditer(r"\b(?:did|does)\s+(.+?)\s+(?:hold|have|report|generate|earn|announce)\b", q, re.I):
        value = _hw4_clean_entity(match.group(1))
        if not any(abs(match.end(1) - b) <= 2 for _, b, _ in spans):
            spans.append((match.start(1), match.end(1), value))
    # A broker is the actor doing the rating/forecast, rather than the subject.
    broker_spans = []
    for match in re.finditer(
        r"\b(?:does|did|by|from)\s+(.+?)\s+(?:set|assign|give|forecast|estimate|rate|recommend|expect|project)\b", q, re.I
    ):
        broker_spans.append((match.start(1), match.end(1)))
    for match in re.finditer(r"\b(.+?)'s\s+(?:rating|target price|forecast|estimate|research|results review)\b", q, re.I):
        # Only the immediately preceding proper-name span is an actor candidate.
        broker_spans.extend((s, e) for s, e, _ in spans if e >= match.end(1) - 2 and e <= match.end(1) + 2)
    result = []
    for start, end, value in spans:
        if any(start >= a and end <= b + 2 for a, b in broker_spans):
            continue
        if re.search(r"\b(?:Equity Research|Securities|Capital Markets|Investment Research)\b", value, re.I):
            continue
        # 'for X', 'X's', comparisons, and a known exact entity are strong signals.
        result.append((start, end, value))
    return result

def _hw4_query_companies(question):
    q = _hw4_norm(question)
    registry = globals().get("_COMPANY_NAMES", set())
    known = {_hw4_company_key(name): str(name) for name in registry if _hw4_company_key(name)}
    candidates = _hw4_entity_candidates(q)
    chosen = []
    occupied = []
    for start, end, value in candidates:
        key = _hw4_company_key(value)
        if key in known:
            chosen.append((start, value))
            occupied.append((start, end))
        else:
            # Do not let a known shorter name match inside an unknown longer one.
            occupied.append((start, end))
    for key, display in sorted(known.items(), key=lambda kv: -len(kv[0])):
        pattern = r"(?<![\w])" + r"[\s\W]+".join(re.escape(w) for w in key.split()) + r"(?![\w])"
        for match in re.finditer(pattern, q, re.I):
            if any(match.start() >= a and match.end() <= b for a, b in occupied):
                continue
            chosen.append((match.start(), match.group()))
            occupied.append((match.start(), match.end()))
    # Unknown names are retained, as required by Task 2.2. Prefer spans in the
    # grammatical company position; this excludes a broker before 'forecast for'.
    for start, end, value in candidates:
        if _hw4_company_key(value) in known:
            continue
        before, after = q[max(0, start - 40):start].lower(), q[end:end + 50].lower()
        broker_actor = bool(re.match(r"\s+(?:set|assign|give|forecast|estimate|rate|recommend|expect|project)\b", after))
        if broker_actor or re.search(r"\b(?:broker|analyst|audit firm)\s*$", before):
            continue
        if chosen:
            is_comparison = bool(re.search(r"which company|compar|versus|\bvs\b|higher.*than|more.*than|less.*than", q, re.I))
            comparison_position = is_comparison and bool(re.search(r"\b(?:or|and|than|versus|vs\.?|between|compared with|compared to)\s*$", before)
                                       or re.match(r"\s+(?:or|and|versus|vs\.?)\b", after))
            possessive_position = bool(re.match(r"(?:'s|')\b", after))
            if not comparison_position and not possessive_position:
                # A named region, segment or person in a question about a known
                # company is not automatically a second company.
                continue
        chosen.append((start, value))
    unique = {}
    for position, name in sorted(chosen):
        unique.setdefault(_hw4_company_key(name), name)
    return list(unique.values())

def _hw4_field_patterns(question):
    """Finance vocabulary only: no corpus-specific labels or answers."""
    q = _hw4_norm(question).lower()
    rules = [
        (r"chief financial officer|\bcfo\b", [r"chief financial officer|\bcfo\b"]),
        (r"chief executive officer|\bceo\b", [r"chief executive officer|\bceo\b"]),
        (r"\bauditor\b|audit firm", [r"\bauditor\b|audit firm|independent audit"]),
        (r"headquarter|\bcity\b.*\bbased\b", [r"headquarter|registered office|based in"]),
        (r"target price|price target", [r"target price|price target"]),
        (r"\brating\b|recommendation", [r"\brating\b|\bBUY\b|\bHOLD\b|\bREDUCE\b"]),
        (r"receivable", [r"receivable"]),
        (r"cash.*operating activit|cash (?:generated|flow|flows).*operat|operating cash", [r"cash.*operating|operating.*cash"]),
        (r"cash(?: and cash equivalents)?", [r"cash and cash equivalents|cash equivalents"]),
        (r"gross profit|gross margin", [r"gross profit|gross margin"]),
        (r"operating profit|operating income|operating margin", [r"operating profit|operating income|operating margin"]),
        (r"net profit|net income|profit for the year", [r"net profit|net income|profit for the year"]),
        (r"earning.*per share|\beps\b", [r"earnings per share|\beps\b"]),
        (r"research and development|\br&d\b", [r"research and development|\br&d\b"]),
        (r"capital expenditure|\bcapex\b|purchases? of property", [r"capital expenditure|\bcapex\b|purchases? of property"]),
        (r"total assets", [r"total assets"]),
        (r"total liabilities", [r"total liabilities"]),
        (r"total equity|shareholders.? equity", [r"total equity|shareholders.? equity"]),
        (r"borrowings?|\bdebt\b", [r"borrowing|\bdebt\b"]),
        (r"employee|headcount|staff|workforce", [r"employee|headcount|staff|workforce"]),
        (r"repurchase|buyback", [r"repurchase|buyback"]),
        (r"\brevenue\b|\bsales\b", [r"\brevenue\b|\bsales\b"]),
        (r"dividend", [r"dividend"]),
        (r"inventor", [r"inventor"]),
    ]
    # Multiple requested qualifiers are scored by lexical overlap; this list
    # chooses the main requested field and avoids accidentally choosing revenue
    # inside 'cost of revenue'.
    if re.search(r"cost of (?:revenue|sales)", q):
        return [r"cost of (?:revenue|sales)"]
    for query_pattern, evidence_patterns in rules:
        if re.search(query_pattern, q, re.I):
            return evidence_patterns
    return []

def _hw4_bm25(index, i, query_tokens):
    tf = index["tf"][i]
    length = index["lengths"][i]
    denominator = 1.2 * (0.25 + 0.75 * length / max(1, index["avg_len"]))
    return sum(index["idf"].get(w, 0.0) * tf.get(w, 0) * 2.2 / (tf.get(w, 0) + denominator)
               for w in query_tokens if tf.get(w))

def _hw4_eligible(chunk, parsed, question=""):
    meta = chunk.metadata
    kind, year = parsed["doc_type"], parsed["fiscal_year"]
    if meta.get("doc_type") != kind:
        return False
    if year is None:
        return True
    doc_year = meta.get("fiscal_year")
    if kind == "annual_report":
        if re.search(r"\bcfo\b|\bceo\b|chief .*officer|\bauditor\b|audit firm|audited|chairman|chairperson", question, re.I):
            # A current officer/auditor list is not a comparative financial
            # statement. Do not infer the preceding year's appointment from it.
            return doc_year == year
        # Annual tables disclose current and prior fiscal years. A future-year
        # paragraph is not evidence of an actual future financial statement.
        return doc_year in (year, year + 1)
    # Forecast questions ask for the estimate year, not the report's fiscal year.
    if doc_year == year:
        return True
    return bool(re.search(rf"(?<!\d)(?:FY\s*)?{year}(?:[AE])?(?!\d)", chunk.page_content, re.I))

def _hw4_score(index, i, question, parsed, tokens, fields):
    chunk = index["chunks"][i]
    text = chunk.page_content
    score = _hw4_bm25(index, i, tokens)
    if not RETRIEVAL_OPTIONS.get("field_boost", True):
        return score
    lines = text.splitlines()
    field_lines = [line for line in lines if any(re.search(p, line, re.I) for p in fields)]
    if fields:
        score += 7.0 if field_lines else -8.0
    year = parsed["fiscal_year"]
    if year is not None:
        year_pattern = rf"(?<!\d)(?:FY\s*)?{year}(?:[AE])?(?!\d)"
        score += 3.0 if any(re.search(year_pattern, line, re.I) for line in field_lines) else 0.0
        if chunk.metadata.get("fiscal_year") == year:
            score += 1.5
    # Table lines bind numbers to the requested field and are more reliable than
    # the rounded letter to shareholders or an incidental narrative reference.
    numeric_question = bool(re.search(r"how much|how many|what (?:was|were)|in usd|million|billion|revenue|receivable|cash|profit|employee|income|assets|liabilities|equity|borrowing|inventor", question, re.I))
    if numeric_question and any("|" in line and re.search(r"\d", line) for line in field_lines):
        score += 4.0
    # Count specific query words in the field's line, rather than only somewhere
    # in a large chunk. Useful for segment/region and current/previous estimates.
    if field_lines:
        score += max(len(set(_hw4_words(line)) & set(tokens)) for line in field_lines) * 0.75
    if parsed["doc_type"] == "research_report" and re.search(r"forecast|estimate", question, re.I):
        if re.search(r"new|revised|now expect|raise|lower", text, re.I):
            score += 1.5
        if re.search(r"peer comparison|peer valuation|peer group", text, re.I):
            score -= 5.0
    return score

def _hw4_requested_concepts(question, parsed):
    """Extract metric/object slots; request wording is not financial evidence.

    The slots are company possessives, the object of 'how much/what ... did',
    expenditure objects, and a qualified customer/segment/region. This leaves
    politeness, answer-format instructions, and comparison adjectives outside
    answerability checks rather than attempting to blacklist every such word.
    """
    q = _hw4_norm(question)
    for company in sorted(parsed["companies"], key=len, reverse=True):
        pattern = r"(?<!\w)" + r"[\s\W]+".join(re.escape(w) for w in _hw4_company_key(company).split()) + r"(?!\w)"
        q = re.sub(pattern, "ENTITY", q, flags=re.I)
    # Units are output formatting, not part of the requested financial concept.
    q = re.sub(r"\b(?:(?:expressed|measured|denominated|reported|stated|shown|given|quoted)\s+)?in\s+(?:USD|US dollars?|dollars?|millions?|billions?|percent)\b.*", "", q, flags=re.I)
    end = r"(?=\s+(?:at|in|during|for|as of|on|generate|generated|earn|earned|hold|held)\b|[,?]|$)"
    patterns = [
        r"\bENTITY(?:'s|')\s+(.+?)" + end,
        r"\b(?:what|how much|how many)\s+(?:was|were|is|are)\s+(.+?)\s+(?:of|for)\s+ENTITY\b",
        r"\b(?:how much|how many|what)\s+(.+?)\s+(?:did|does|has|have)\b",
        r"\b(?:spend|spent|spending)\s+on\s+(.+?)" + end,
        r"\bfrom\s+(?:its|their|the|a|an)\s+(.+?)" + end,
        r"\b(?:generate|generated|earn|earned)\s+(?:revenue\s+)?in\s+(.+?)(?=\s+(?:in|during|for|at)\s+(?:FY\s*\d{4}|fiscal|the year|(?:19|20)\d{2})\b|[?]|$)",
    ]
    concepts = []
    for pattern in patterns:
        for match in re.finditer(pattern, q, re.I):
            phrase = match.group(1)
            if "ENTITY" in phrase:
                continue
            phrase = re.sub(r"\b(?:the )?(?:value|amount|number|size|level)\s+of\b", "", phrase, flags=re.I)
            # Focus on the noun phrase before a relative/action clause.
            phrase = re.split(r"\b(?:that|which|does|did|has|have|was|were|is|are|guide|guided)\b", phrase, maxsplit=1, flags=re.I)[0]
            words = set(_hw4_words(phrase))
            words -= {"value", "amount", "number", "size", "level", "approximately", "approximate",
                      "largest", "smallest", "main", "major", "primary", "consolidated", "investment"}
            words = {w for w in words if not re.search(r"\d", w)}
            if words:
                concepts.append(words)
    return concepts

def _hw4_supported(index, candidate_ids, question, parsed, tokens, fields):
    if not candidate_ids:
        return False
    text = "\n".join(index["chunks"][i].page_content for i in candidate_ids)
    if fields and not any(re.search(pattern, text, re.I) for pattern in fields):
        return False
    # Coverage is checked only for the metric/object phrases, not all question
    # words. A low BM25 score or an unfamiliar request prefix is not evidence
    # that the requested figure is absent.
    vocabulary = set(_hw4_words(text))
    for concept in _hw4_requested_concepts(question, parsed):
        if concept - vocabulary:
            return False
    if not fields and not _hw4_requested_concepts(question, parsed):
        # No recognized metric and no extractable metric phrase: preserve the
        # evidence for the fixed generator rather than inventing a rejection.
        return True
    return True


def table_to_text(table_html: str) -> str:
    """Convert each financial table row into explicit label/column/value facts."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if table is None:
        return _hw4_clean_text(soup)
    lines = []
    caption = table.find("caption", recursive=False)
    if caption:
        lines.append(_hw4_clean_text(caption))
    rows, grid, header_flags = _hw4_table_grid(table)
    width = max((max(row, default=-1) + 1 for row in grid), default=0)
    headers = []
    for c in range(width):
        values = []
        for r in range(len(rows)):
            value = grid[r].get(c, "")
            if header_flags[r] and value and value not in values:
                values.append(value)
        headers.append(" / ".join(values))
    # Preserve header-only tables, and every original header even for blank rows.
    if any(headers):
        header_text = "Columns: " + " | ".join(h for h in headers if h)
        lines.extend(_hw4_split_text(header_text, 400))
    for r, row in enumerate(rows):
        if header_flags[r]:
            continue
        values = [grid[r].get(c, "") for c in range(width)]
        if not any(values):
            continue
        label = values[0] if values else ""
        pairs = []
        for c in range(1, width):
            if values[c]:
                pairs.append((headers[c], values[c]))
        # First-column headers can carry indispensable units/meaning.
        if label and headers and headers[0] and headers[0].lower() not in {
            "metric", "item", "line item", "description", "indicator", "company"
        }:
            label = headers[0] + ": " + label
        lines.extend(_hw4_emit_table_row(label, pairs))
    if not rows:
        # Unusual but valid HTML tables can contain direct text without <tr>.
        text = _hw4_clean_text(table)
        if text and text not in lines:
            lines.extend(_hw4_split_text(text, 400))
    return "\n".join(line for line in lines if line)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Produce bounded, section-aware chunks with explicit financial metadata."""
    soup = BeautifulSoup(html, "html.parser")
    metadata = _hw4_document_metadata(file_name, soup)
    max_chars = int(globals().get("MAX_CHUNK_CHARS", 1500))
    chunks = []
    heading_path = {}
    section = ""
    parts = []

    def prefix():
        fields = f"{metadata['company']} | FY{metadata['fiscal_year']} | {metadata['doc_type']}"
        if section:
            fields += "\n" + section
        # Headers are context, and must leave room for actual source text.
        return fields[:min(420, max_chars // 3)] + "\n"

    def flush():
        nonlocal parts
        if parts:
            content = prefix() + "\n".join(parts)
            chunk_metadata = dict(metadata)
            if section:
                chunk_metadata["section"] = section
            chunks.append(Document(page_content=content, metadata=chunk_metadata))
            parts = []

    def append_text(text, repeat_caption=""):
        nonlocal parts
        text = text.strip()
        if not text:
            return
        content_budget = max_chars - len(prefix())
        caption = repeat_caption.strip()
        # If a caption is abnormally large, its complete source text is handled
        # as ordinary content; only a short faithful prefix is repeated.
        repeated = caption[:min(280, content_budget // 3)]
        for piece in _hw4_split_text(text, max(1, content_budget - (len(repeated) + 1 if repeated else 0))):
            used = sum(len(x) for x in parts) + max(0, len(parts) - 1)
            if parts and used + 1 + len(piece) > content_budget:
                flush()
                if repeated and piece != repeated:
                    parts.append(repeated)
            elif not parts and repeated and piece != repeated:
                parts.append(repeated)
            parts.append(piece)

    for kind, value in _hw4_body_blocks(soup.body or soup):
        if kind == "heading":
            level, text = value
            flush()
            for old_level in list(heading_path):
                if old_level >= level:
                    del heading_path[old_level]
            heading_path[level] = text
            section = " > ".join(heading_path[key] for key in sorted(heading_path) if key > 1)
            append_text(text)
        elif kind == "table":
            table_text, caption = value
            for line in table_text.splitlines():
                append_text(line, caption if line != caption else "")
        else:
            append_text(value)
    flush()
    if not chunks:
        # The interface requires a document even for a genuinely empty source.
        chunks.append(Document(page_content=prefix().rstrip(), metadata=dict(metadata)))
    return chunks


def parse_query(question: str) -> dict:
    q = _hw4_norm(question)
    years = re.findall(r"(?<!\d)(?:FY\s*)?((?:19|20)\d{2})(?!\d)", q, re.I)
    low = q.lower()
    if re.search(r"earnings[ -]call|conference call|earnings conference|management.*guidance|guidance.*management", low):
        kind = "earnings_call"
    elif re.search(r"\bbroker\b|\brating\b|target price|price target|\bforecast\w*\b|\bestimat\w*\b|results review|equity research|research report", low):
        kind = "research_report"
    else:
        kind = "annual_report"
    return {"companies": _hw4_query_companies(q), "fiscal_year": int(years[0]) if years else None, "doc_type": kind}


def build_index(chunks: list) -> dict:
    normalize_tokens = RETRIEVAL_OPTIONS.get("token_normalization", True)
    counters = [Counter(_hw4_words(c.page_content, normalize_tokens)) for c in chunks]
    lengths = [sum(tf.values()) for tf in counters]
    dfs = Counter()
    groups = defaultdict(list)
    sources = defaultdict(list)
    registry = globals().setdefault("_COMPANY_NAMES", set())
    for i, (chunk, tf) in enumerate(zip(chunks, counters)):
        dfs.update(tf.keys())
        company = chunk.metadata.get("company", "")
        if company:
            registry.add(company)
        groups[_hw4_company_key(company)].append(i)
        sources[chunk.metadata.get("source", "")].append(i)
    n = len(chunks)
    return {"chunks": list(chunks), "tf": counters, "lengths": lengths,
            "avg_len": sum(lengths) / max(1, n),
            "idf": {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in dfs.items()},
            "groups": dict(groups), "sources": dict(sources),
            "normalize_tokens": normalize_tokens}


def retrieve(index, question: str) -> list:
    if not index or not index.get("chunks"):
        return []
    parsed = parse_query(question)
    filtering = RETRIEVAL_OPTIONS.get("metadata_filter", True)
    abstain = RETRIEVAL_OPTIONS.get("abstention", True)
    fields = _hw4_field_patterns(question)
    query_tokens = _hw4_words(question, index.get("normalize_tokens", True))
    company_keys = [_hw4_company_key(name) for name in parsed["companies"]]
    if filtering and abstain and (not company_keys or any(k not in index["groups"] for k in company_keys)):
        return []
    if filtering:
        pools = [[i for i in index["groups"].get(company, []) if _hw4_eligible(index["chunks"][i], parsed, question)]
                 for company in company_keys]
        if not pools:
            pools = [[i for i, c in enumerate(index["chunks"]) if _hw4_eligible(c, parsed, question)]]
    else:
        pools = [list(range(len(index["chunks"])))]
    if abstain and any(not _hw4_supported(index, pool, question, parsed, query_tokens, fields) for pool in pools):
        return []
    ranked = [sorted(((i, _hw4_score(index, i, question, parsed, query_tokens, fields)) for i in pool),
                     key=lambda item: (-item[1], item[0])) for pool in pools]
    selected = []
    seen = set()
    limit = globals().get("MAX_RETRIEVED", 5)
    if RETRIEVAL_OPTIONS.get("comparison_balance", True) and len(ranked) > 1:
        # Reserve one passage per entity before allocating the remaining slots.
        for candidates in ranked:
            if candidates and len(selected) < limit:
                i, score = candidates[0]
                if i not in seen:
                    selected.append((i, score))
                    seen.add(i)
    remaining = sorted((item for candidates in ranked for item in candidates), key=lambda item: (-item[1], item[0]))
    for i, score in remaining:
        if len(selected) >= limit:
            break
        if i not in seen:
            selected.append((i, score))
            seen.add(i)
    selected.sort(key=lambda item: (-item[1], item[0]))
    return [index["chunks"][i] for i, _ in selected]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
