"""Reproducible, cumulative component ablations for FTEC5660 Homework 4.

Examples:
    python ablation.py --offline
    python ablation.py --output evaluation/online --resume
    python ablation.py --variants V9 --output evaluation/final

Ground truth is used only by this evaluation script, after retrieval. The submitted
retriever does not read it. Offline runs deliberately leave answers and accuracy
unmeasured; they are not substitutes for the required end-to-end results.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4


VARIANTS = [
    ("B0", "Naive get_text + recursive splitter + rank_bm25", "naive", "rank_bm25", ()),
    ("V1", "Add explicit table row/column serialization", "tables", "rank_bm25", ()),
    ("V2", "Replace fixed chunks with section-based boundaries", "sections_no_header", "rank_bm25", ()),
    ("V3", "Add company/year/section context headers", "structured", "rank_bm25", ()),
    ("V4", "Replace BM25 scorer with positive-IDF BM25", "structured", "student", ()),
    ("V5", "Add financial token normalization", "structured", "student", ("token_normalization",)),
    ("V6", "Add parsed company/type/year metadata filtering", "structured", "student", ("token_normalization", "metadata_filter")),
    ("V7", "Add requested-field and exact-table boosts", "structured", "student", ("token_normalization", "metadata_filter", "field_boost")),
    ("V8", "Reserve evidence slots for each comparison company", "structured", "student", ("token_normalization", "metadata_filter", "field_boost", "comparison_balance")),
    ("V9", "Add evidence-support abstention", "structured", "student", ("token_normalization", "metadata_filter", "field_boost", "comparison_balance", "abstention")),
]


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _csv_write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "NA" if row.get(key) is None else row.get(key, "") for key in fields})


def _error_text(error):
    text = f"{type(error).__name__}: {error}"
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        text = text.replace(key, "[redacted]")
    return text[:1000]


def _fraction(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _fixed_chunks(filename, html, serialize_tables):
    soup = BeautifulSoup(html, "html.parser")
    # The same HTML-derived metadata is required even in the naive baseline.
    metadata = hw4._hw4_document_metadata(filename, soup)
    if serialize_tables:
        for table in list(soup.find_all("table")):
            table.replace_with(NavigableString("\n" + hw4.table_to_text(str(table)) + "\n"))
    text = soup.get_text()
    splitter = RecursiveCharacterTextSplitter(chunk_size=hw4.MAX_CHUNK_CHARS, chunk_overlap=150)
    return [Document(page_content=part, metadata=dict(metadata)) for part in splitter.split_text(text)]


def _make_chunks(corpus, strategy):
    chunks_by_file, errors = {}, {}
    registry = getattr(hw4, "_COMPANY_NAMES", None)
    if registry is not None:
        registry.clear()
    for filename, html in corpus.items():
        try:
            if strategy in {"structured", "sections_no_header"}:
                result = hw4.chunk_document(filename, html)
                if strategy == "sections_no_header":
                    # Keep the identical boundaries/content budget so the next
                    # variant changes only the contextual prefix, not splitting.
                    stripped = []
                    for chunk in result:
                        meta = chunk.metadata
                        fields = f"{meta['company']} | FY{meta['fiscal_year']} | {meta['doc_type']}"
                        if meta.get("section"):
                            fields += "\n" + meta["section"]
                        prefix = fields[:min(420, hw4.MAX_CHUNK_CHARS // 3)] + "\n"
                        if not chunk.page_content.startswith(prefix):
                            raise ValueError("Context-prefix format changed; update the V2 removal before comparing variants")
                        stripped.append(Document(page_content=chunk.page_content[len(prefix):], metadata=dict(meta)))
                    result = stripped
                chunks_by_file[filename] = result
            else:
                chunks_by_file[filename] = _fixed_chunks(filename, html, strategy == "tables")
        except Exception as error:
            chunks_by_file[filename] = []
            errors[filename] = _error_text(error)
    return chunks_by_file, errors


def _valid_results(result, chunks):
    # Match the official runner's acceptance rule: text must belong to a chunk
    # produced by this configuration, and it must return at most five chunks.
    by_text = {}
    for chunk in chunks:
        by_text.setdefault(chunk.page_content, []).append(chunk)
    valid = isinstance(result, (list, tuple)) and len(result) <= hw4.MAX_RETRIEVED
    accepted = []
    for chunk in result if isinstance(result, (list, tuple)) else []:
        matches = by_text.get(getattr(chunk, "page_content", None), [])
        if not matches:
            valid = False
            continue
        source = (getattr(chunk, "metadata", None) or {}).get("source")
        accepted.append(next((c for c in matches if c.metadata.get("source") == source), matches[0]))
    return accepted[:hw4.MAX_RETRIEVED], valid


def _answer_cache_key(question, chunks):
    value = json.dumps({"model": hw4.LLM_MODEL, "prompt": hw4.GENERATOR_PROMPT,
                        "question": question, "context": hw4.format_context(chunks)},
                       sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()


def _generate_answers(questions, retrieved, offline, cache, cache_path, workers, cached_only=False):
    answers, errors, statuses = {}, {}, {}
    if offline:
        return {qid: None for qid in questions}, errors, {qid: "not_run_offline" for qid in questions}
    pending = []
    for qid, question in questions.items():
        if not retrieved[qid]:
            answers[qid], statuses[qid] = hw4.generate(question, []) , "abstained"
            continue
        key = _answer_cache_key(question, retrieved[qid])
        if isinstance(cache.get(key), str) and cache[key].strip():
            answers[qid], statuses[qid] = cache[key], "cached_identical_generator_input"
        elif cached_only:
            answers[qid], statuses[qid] = None, "pending_generation"
        else:
            pending.append((qid, question, key))

    def ask(item):
        qid, question, key = item
        try:
            answer = hw4.generate(question, retrieved[qid])
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("The generator returned an empty answer")
            return qid, key, answer, None
        except Exception as error:
            return qid, key, None, _error_text(error)

    def collect(result):
        qid, key, answer, error = result
        answers[qid] = answer
        if error:
            errors[qid], statuses[qid] = error, "generator_error"
        else:
            cache[key], statuses[qid] = answer, "generated"
        _json_write(cache_path, cache)

    # Initialize the provided lazy generator once before parallel calls.
    if pending:
        collect(ask(pending.pop(0)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ask, item) for item in pending]
        for future in as_completed(futures):
            collect(future.result())
    return answers, errors, statuses


def run_variant(spec, corpus, questions, gold, doc_meta, tables, args, cache):
    variant, change, chunk_strategy, scorer, enabled = spec
    start = time.perf_counter()
    saved_options = dict(hw4.RETRIEVAL_OPTIONS)
    before_usage = hw4.GENERATOR_USAGE.summary()
    try:
        hw4.RETRIEVAL_OPTIONS.update({name: name in enabled for name in saved_options})
        chunks_by_file, document_errors = _make_chunks(corpus, chunk_strategy)
        chunks = [chunk for filename in sorted(chunks_by_file) for chunk in chunks_by_file[filename]
                  if isinstance(chunk, Document) and len(chunk.page_content) <= hw4.MAX_CHUNK_CHARS]
        if not chunks:
            raise RuntimeError("No valid chunks; cannot evaluate retrieval.")
        if scorer == "rank_bm25":
            # Baseline is strictly the requested lower-cased whitespace BM25.
            # Hyperparameters are held fixed across all variants (k1=1.2,b=.75).
            index = BM25Okapi([c.page_content.lower().split() for c in chunks], k1=1.2, b=0.75)
        else:
            index = hw4.build_index(chunks)
        index_seconds = time.perf_counter() - start
        retrieved, validity, retrieval_errors = {}, {}, {}
        for qid, question in questions.items():
            try:
                if scorer == "rank_bm25":
                    scores = index.get_scores(question.lower().split())
                    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))
                    result = [chunks[i] for i in order[:hw4.MAX_RETRIEVED]]
                else:
                    result = hw4.retrieve(index, question)
                retrieved[qid], validity[qid] = _valid_results(result, chunks)
            except Exception as error:
                retrieved[qid], validity[qid] = [], False
                retrieval_errors[qid] = _error_text(error)
        retrieval_seconds = time.perf_counter() - start - index_seconds

        # Parser accuracy is a separate diagnostic for every row. Neither the
        # B0 retriever nor V1/V2/V3 calls the parser. Only V6+ uses it to filter.
        parsed, parsing_errors = {}, {}
        for qid, question in questions.items():
            try:
                parsed[qid] = hw4.parse_query(question)
            except Exception as error:
                parsed[qid] = {}
                parsing_errors[qid] = _error_text(error)
        answers, generation_errors, statuses = _generate_answers(
            questions, retrieved, args.offline, cache, args.output / "generator_cache.json", args.workers,
            cached_only=args.cached_only
        )
        rows = []
        for qid, question in questions.items():
            expected = (gold or {}).get(qid)
            correct = hw4.answer_correct(answers[qid], expected) if expected and answers[qid] is not None else None
            row = {"id": qid, "category": expected["category"] if expected else "", "question": question,
                   "parsed": json.dumps(parsed[qid], ensure_ascii=False),
                   "parse_score": hw4.parse_score(parsed[qid], expected) if expected else None,
                   "retrieved": ";".join(sorted({c.metadata.get("source", "") for c in retrieved[qid]})),
                   "valid": validity[qid],
                   "retrieval_hit": hw4.retrieval_hit(retrieved[qid], expected) if expected and expected["evidence"] else "",
                   "answer": answers[qid], "correct": correct,
                   "expected": expected["answer"] if expected and correct is False else "",
                   "generator_status": statuses[qid],
                   "error": generation_errors.get(qid, retrieval_errors.get(qid, parsing_errors.get(qid, "")))}
            rows.append(row)
        target = args.output / variant
        target.mkdir(parents=True, exist_ok=True)
        _csv_write(target / "results.csv", rows)
        _json_write(target / "retrieved_chunks.json", {
            qid: [{"page_content": c.page_content, "metadata": c.metadata} for c in result]
            for qid, result in retrieved.items()
        })
        document_problems = {
            filename: hw4.document_problems(chunks_by_file.get(filename), document_errors.get(filename), meta, filename)
            for filename, meta in (doc_meta or {}).items()
        }
        table_scores = [hw4.table_score(
            BeautifulSoup(table["html"], "html.parser").get_text() if chunk_strategy == "naive"
            else hw4.table_to_text(table["html"]), table
        ) for table in tables or []]
        scored = [row for row in rows if gold and row["id"] in gold]
        answerable = [row for row in scored if gold[row["id"]]["evidence"]]
        unanswerable = [row for row in scored if not gold[row["id"]]["evidence"]]
        kept = _fraction(bool(row["retrieved"]) for row in answerable)
        rejected = _fraction(not row["retrieved"] for row in unanswerable)
        recall = _fraction(row["retrieval_hit"] for row in answerable)
        valid_nonempty = _fraction(row["valid"] and bool(row["retrieved"]) for row in answerable)
        parse_accuracy = _fraction(row["parse_score"] for row in scored)
        pending_ids = [row["id"] for row in scored if row["answer"] is None]
        accuracy = None if args.offline or generation_errors or pending_ids else _fraction(row["correct"] for row in scored)
        after_usage = hw4.GENERATOR_USAGE.summary()
        usage = {key: after_usage[key] - before_usage[key] for key in after_usage}
        metrics = {
            "variant": variant, "change_from_previous": change,
            "chunk_strategy": chunk_strategy, "scorer": scorer,
            "enabled_retrieval_options": list(enabled),
            "mode": "offline" if args.offline else "cached_only" if args.cached_only else "online",
            "hw4_sha256": hashlib.sha256(Path(hw4.__file__).read_bytes()).hexdigest(),
            "questions": len(questions), "documents": len(corpus), "chunks": len(chunks),
            "max_chunk_chars": max(len(c.page_content) for c in chunks),
            "table_cells_score": _fraction(table_scores),
            "documents_pass": _fraction(not value for value in document_problems.values()),
            "valid_nonempty": valid_nonempty, "parse_fields_accuracy": parse_accuracy,
            "parse_used_in_retrieval": "metadata_filter" in enabled,
            "recall_at_5": recall, "answerable_kept": kept, "unanswerable_rejected": rejected,
            "answer_accuracy": accuracy, "generator_errors": len(generation_errors),
            "index_seconds": index_seconds, "retrieval_seconds": retrieval_seconds,
            "total_seconds": time.perf_counter() - start, "generator_usage_this_run": usage,
            "cached_answers": sum(status.startswith("cached") for status in statuses.values()),
            "pending_answer_ids": pending_ids,
            "document_problems": {key: value for key, value in document_problems.items() if value},
            "retrieval_errors": retrieval_errors, "parsing_errors": parsing_errors,
            "generation_errors": generation_errors,
            "retrieval_miss_ids": [row["id"] for row in answerable if not row["retrieval_hit"]],
            "false_abstention_ids": [row["id"] for row in answerable if not row["retrieved"]],
            "false_acceptance_ids": [row["id"] for row in unanswerable if row["retrieved"]],
            "wrong_answer_ids": [row["id"] for row in scored if row["correct"] is False],
        }
        if scored:
            points = {"1.1": 8 * (metrics["table_cells_score"] or 0),
                      "1.2": 7 * (metrics["documents_pass"] or 0),
                      "2.1": 5 * (valid_nonempty or 0),
                      "2.2": 10 * (parse_accuracy or 0),
                      "2.3": 15 * hw4.clip(((recall or 0) - 0.5) / 0.4),
                      "3": 10 * hw4.clip((kept or 0) + (rejected or 0) - 1),
                      "4": 20 * accuracy if accuracy is not None else None}
            metrics["points"] = points
            metrics["offline_points_out_of_55"] = sum(points[task] for task in points if task != "4")
            metrics["task_1_to_4_points_out_of_75"] = sum(points.values()) if accuracy is not None else None
        _json_write(target / "metrics.json", metrics)
        print(f"{variant}: recall={recall!s} kept={kept!s} rejected={rejected!s} accuracy={accuracy!s}", flush=True)
        return metrics
    finally:
        hw4.RETRIEVAL_OPTIONS.clear()
        hw4.RETRIEVAL_OPTIONS.update(saved_options)


def write_summary(output):
    summary = []
    fields = ["variant", "change_from_previous", "mode", "chunks", "table_cells_score", "documents_pass",
              "valid_nonempty", "parse_fields_accuracy", "recall_at_5", "answerable_kept",
              "unanswerable_rejected", "answer_accuracy", "generator_errors", "total_seconds"]
    for spec in VARIANTS:
        path = output / spec[0] / "metrics.json"
        if path.exists():
            summary.append(json.loads(path.read_text(encoding="utf-8")))
    _csv_write(output / "summary.csv", summary, fields)
    lines = ["| Variant | Change from previous | Recall@5 | Answerable kept | Unanswerable rejected | Answer accuracy |",
             "|---|---|---:|---:|---:|---:|"]
    def pct(value):
        return "NA (not measured)" if value is None else f"{value:.1%}"
    for row in summary:
        lines.append(f"| {row['variant']} | {row['change_from_previous']} | {pct(row['recall_at_5'])} | "
                     f"{pct(row['answerable_kept'])} | {pct(row['unanswerable_rejected'])} | {pct(row['answer_accuracy'])} |")
    lines.extend(["", "Each row changes one component relative to the preceding row. V2 changes chunk boundaries;",
                  "V3 adds context headers without moving those boundaries. V4 isolates the IDF formula;",
                  "V5 changes tokenization separately. All other hyperparameters are held fixed.",
                  "V3 and V4 both count repeated query tokens, as in rank_bm25.",
                  "Parser accuracy is a separate diagnostic; B0/V1/V2/V3 retrieval never invokes query parsing.",
                  "Offline runs do not call the generator, and answer accuracy is not inferred from retrieval recall.",
                  "Missing answers and generator errors leave aggregate answer accuracy unreported.",
                  "With --resume, a cached answer is reused only for an identical model, prompt, question and context."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, default=Path("public_test"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/ablation"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Measure retrieval only; do not call DeepSeek")
    mode.add_argument("--cached-only", action="store_true", help="Reuse identical generator inputs; mark cache misses as pending without API calls")
    parser.add_argument("--variants", nargs="+", choices=[spec[0] for spec in VARIANTS], help="Subset to run, in pipeline order")
    parser.add_argument("--resume", action="store_true", help="Reuse successful, identical fixed-generator calls")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    if not args.offline and not args.cached_only and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is required for online evaluation; use --offline for retrieval-only metrics")
    corpus = hw4.load_corpus(args.data_folder / "corpus")
    questions = hw4.load_json(args.data_folder / "questions.json")
    if not corpus or not questions:
        parser.error("data-folder must contain nonempty corpus/ and questions.json")
    gold = hw4.load_json(args.data_folder / "ground_truth.json")
    doc_meta = hw4.load_json(args.data_folder / "docs.json")
    tables = hw4.load_json(args.data_folder / "tables.json")
    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "generator_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if (args.resume or args.cached_only) and cache_path.exists() else {}
    selected = set(args.variants or [spec[0] for spec in VARIANTS])
    for spec in VARIANTS:
        if spec[0] in selected:
            run_variant(spec, corpus, questions, gold, doc_meta, tables, args, cache)
            write_summary(args.output)


if __name__ == "__main__":
    main()
