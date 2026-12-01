"""Additional development checks; never imported by the submitted retriever.

Gold answers are used only to score retrieval after it has run. No model is called.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from rank_bm25 import BM25Okapi

import hw4


def score(corpus, questions, gold):
    hw4._COMPANY_NAMES.clear()
    chunks = [c for name, html in corpus.items() for c in hw4.chunk_document(name, html)]
    index = hw4.build_index(chunks)
    valid_ids = {id(c) for c in chunks}
    failures = {"parse": [], "retrieval": [], "false_abstention": [], "false_acceptance": [], "validity": []}
    for qid, question in questions.items():
        parsed = hw4.parse_query(question)
        result = hw4.retrieve(index, question)
        if hw4.parse_score(parsed, gold[qid]) != 1:
            failures["parse"].append(qid)
        if not isinstance(result, list) or len(result) > 5 or any(id(c) not in valid_ids for c in result):
            failures["validity"].append(qid)
        if gold[qid]["evidence"]:
            if not hw4.retrieval_hit(result, gold[qid]):
                failures["retrieval"].append(qid)
            if not result:
                failures["false_abstention"].append(qid)
        elif result:
            failures["false_acceptance"].append(qid)
    return {"questions": len(questions), "answerable": sum(bool(g["evidence"]) for g in gold.values()),
            "failures": failures, "all_passed": not any(failures.values())}


def check_bm25(corpus, questions):
    """Compare the custom scorer with rank_bm25 using the same positive IDFs."""
    chunks = [c for name in sorted(corpus)
              for c in hw4.chunk_document(name, corpus[name])]
    options = dict(hw4.RETRIEVAL_OPTIONS)
    try:
        hw4.RETRIEVAL_OPTIONS["token_normalization"] = False
        index = hw4.build_index(chunks)
    finally:
        hw4.RETRIEVAL_OPTIONS.clear()
        hw4.RETRIEVAL_OPTIONS.update(options)
    reference = BM25Okapi([c.page_content.lower().split() for c in chunks], k1=1.2, b=0.75)
    reference.idf = dict(index["idf"])
    failures = []
    repeated_queries = 0
    for qid, question in questions.items():
        tokens = question.lower().split()
        repeated_queries += len(tokens) != len(set(tokens))
        expected = reference.get_scores(tokens)
        if any(not math.isclose(hw4._hw4_bm25(index, i, tokens), float(value),
                                rel_tol=1e-12, abs_tol=1e-12)
               for i, value in enumerate(expected)):
            failures.append(qid)
    return {"questions": len(questions), "queries_with_repeated_tokens": repeated_queries,
            "failures": failures, "all_passed": not failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, default=Path("public_test"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/robustness.json"))
    args = parser.parse_args()
    corpus = hw4.load_corpus(args.data_folder / "corpus")
    questions = hw4.load_json(args.data_folder / "questions.json")
    gold = hw4.load_json(args.data_folder / "ground_truth.json")
    if not corpus or not questions or not gold:
        parser.error("This development check requires the public corpus, questions and gold labels.")
    variants = {
        "original": lambda q: q,
        "polite_prefix": lambda q: "Please provide the answer: " + q,
        "units_paraphrase": lambda q: q.replace("in USD millions", "expressed in USD millions"),
        "staff_synonym": lambda q: q.replace("employees", "staff"),
        "greater_synonym": lambda q: q.replace("higher", "greater"),
        "lowercase": lambda q: q.lower(),
        "curly_apostrophes": lambda q: q.replace("'", "’"),
    }
    results = {name: score(corpus, {qid: transform(q) for qid, q in questions.items()}, gold)
               for name, transform in variants.items()}

    # Rename all known company names and document filenames consistently. This
    # is a transfer check, not additional training data for the implementation.
    docs = hw4.load_json(args.data_folder / "docs.json")
    keys = sorted({hw4.company_key(meta["company"]) for meta in docs.values()})
    words = ["Amber", "Birch", "Cedar", "Dahlia", "Elm", "Fir", "Grove", "Hazel", "Iris", "Juniper"]
    mapping = {name: words[i % len(words)] + " " + words[(i + 3) % len(words)]
               for i, name in enumerate(keys)}
    pattern = re.compile("|".join(r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b"
                                  for name in sorted(keys, key=len, reverse=True)), re.I)
    def rename_text(text):
        return pattern.sub(lambda m: mapping[re.sub(r"\s+", " ", m.group().lower())], text)
    names = {name: f"renamed_{i:03d}.html" for i, name in enumerate(sorted(corpus), 101)}
    def rename_value(value):
        if isinstance(value, str):
            return names.get(value, rename_text(value))
        if isinstance(value, list):
            return [rename_value(v) for v in value]
        if isinstance(value, dict):
            return {k: rename_value(v) for k, v in value.items()}
        return value
    results["renamed_companies_and_files"] = score(
        {names[n]: rename_text(html) for n, html in corpus.items()},
        {qid: rename_text(q) for qid, q in questions.items()}, rename_value(gold))
    regression_cases = {
        "inventory_q040": ("q040", questions["q040"].replace("inventories", "inventory")),
        "inventory_q054": ("q054", questions["q054"].replace("inventories", "inventory")),
        "inventory_noun_phrase": ("q054", "What was the inventory value of Lumen Harbor Foods at 31 December 2025, in USD millions?"),
        "forecast_noun_phrase": ("q029", "What is the FY2026 revenue forecast for Sablewood Retail by Meridian Equity Research, in USD millions?"),
    }
    results["inventory_and_forecast_regressions"] = score(
        corpus, {name: question for name, (_, question) in regression_cases.items()},
        {name: gold[qid] for name, (qid, _) in regression_cases.items()})
    results["bm25_query_multiplicity"] = check_bm25(corpus, questions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for name, result in results.items():
        print(name, "PASS" if result["all_passed"] else result["failures"])
    if not all(result["all_passed"] for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
