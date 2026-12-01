"""Refresh the README from current ablation outputs and the official results CSV."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import ablation
import hw4


ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, default=ROOT / "public_test")
    parser.add_argument("--export-cached-results", action="store_true",
                        help="Export current V9 rows; leave missing answers blank")
    args = parser.parse_args()
    folder = ROOT / "evaluation" / "ablation_online"
    digest = hashlib.sha256((ROOT / "hw4.py").read_bytes()).hexdigest()
    metrics = {}
    for name, *_ in ablation.VARIANTS:
        value = json.loads((folder / name / "metrics.json").read_text())
        if value.get("hw4_sha256") != digest:
            raise SystemExit(f"{name} was not evaluated with the current hw4.py; rerun the ablation.")
        metrics[name] = value

    if args.export_cached_results:
        fields = ["id", "category", "question", "parsed", "parse_score", "retrieved",
                  "valid", "retrieval_hit", "answer", "correct", "expected"]
        rows = read_rows(folder / "V9" / "results.csv")
        with (ROOT / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: "" if row.get(key) == "NA" else row.get(key, "")
                                 for key in fields})

    gold = hw4.load_json(args.data_folder / "ground_truth.json")
    questions = hw4.load_json(args.data_folder / "questions.json")
    rows = read_rows(ROOT / "results.csv")
    if len(rows) != len(questions) or {r["id"] for r in rows} != set(questions):
        raise SystemExit("results.csv does not cover exactly the current questions.")
    if any(r["question"] != questions[r["id"]] for r in rows):
        raise SystemExit("results.csv contains different question text.")
    known = [r for r in rows if r["answer"].strip() and r["answer"] != "NA"]
    correct = sum(hw4.answer_correct(r["answer"], gold[r["id"]]) for r in known)
    final = metrics["V9"]
    remaining = len(rows) - len(known)
    pct = lambda value: f"{value:.1%}"
    recall = lambda name: pct(metrics[name]["recall_at_5"])
    if remaining:
        status = (f"Retrieval evaluation is complete. The current final configuration has {len(known)}/{len(rows)} "
                  f"answers available from identical-input cached generations and empty-retrieval abstentions; "
                  f"{remaining} answers require generation for changed contexts. End-to-end accuracy is pending. "
                  "Run `python run_online.py` to complete the evaluation and refresh this report.")
        final_score = (f"The six components that do not require generation score "
                       f"{final['offline_points_out_of_55']:.0f}/55 on the public set. "
                       f"The {len(known)} available final answers are {correct}/{len(known)} correct; "
                       "Task 4 remains unmeasured until every answer is available.")
    else:
        status = (f"The final configuration answers {correct}/{len(rows)} public questions correctly "
                  f"({pct(correct / len(rows))}). The ablation table below is generated from the saved evaluation outputs.")
        final_score = (f"Tasks 1-4 score {final['offline_points_out_of_55'] + 20 * correct / len(rows):.0f}/75 "
                       "on the public set. The assignment grade uses the private set.")
    table = ["| Variant | Change from previous | Recall@5 | Answerable kept | Unanswerable rejected | Answer accuracy |",
             "|---|---|---:|---:|---:|---:|"]
    for name, *_ in ablation.VARIANTS:
        m = metrics[name]
        accuracy = pct(m["answer_accuracy"]) if m["answer_accuracy"] is not None else f"Pending ({len(m['pending_answer_ids'])} answers)"
        table.append(f"| {name} | {m['change_from_previous']} | {pct(m['recall_at_5'])} | "
                     f"{pct(m['answerable_kept'])} | {pct(m['unanswerable_rejected'])} | {accuracy} |")

    errors = []
    for variant, qid, explanation in [
        ("V2", "q002", "The answer uses the rounded revenue from the narrative instead of the exact table value."),
        ("V1", "q059", "The answer names the later CFO instead of the officer requested for FY2024."),
    ]:
        row = next(r for r in read_rows(folder / variant / "results.csv") if r["id"] == qid)
        if row["correct"] == "False":
            errors.append(f"- {variant}, {qid}: the generator returned `{row['answer']}`; the expected answer is "
                          f"`{gold[qid]['answer']}`. {explanation}")
    robustness = json.loads((ROOT / "evaluation" / "robustness.json").read_text())
    query_checks = sum(v["questions"] for k, v in robustness.items() if k != "bm25_query_multiplicity")
    checks = (f"`robustness_check.py` passes {query_checks} parsing/retrieval checks, covering polite prefixes, "
              "unit wording, employee synonyms, lower-case questions, apostrophes, renamed companies/files, "
              "and four inventory/forecast regression cases. It also compares all chunk scores for 60 queries "
              "against `rank_bm25` with identical positive IDFs, including repeated query words.")
    if not all(v["all_passed"] for v in robustness.values()):
        checks = "Additional checks have failures; see `evaluation/robustness.json`."
    run_path = ROOT / "evaluation" / "official_run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    if run.get("hw4_sha256") == digest and run.get("completed"):
        runtime = f"The official run took {run['seconds']:.1f} seconds, within the 30-minute limit."
    else:
        runtime = "A fresh online run with the revised code is still needed to record the end-to-end runtime. Cached runs do not measure API latency."
    validation_path = ROOT / "evaluation" / "validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    if "online_probe" in validation:
        validation["preparation_probe_error"] = validation.pop("online_probe")
    validation.update({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hw4_sha256": digest,
        "offline_points": final["offline_points_out_of_55"],
        "current_answers_available": len(known), "current_answers_correct": correct,
        "pending_final_answer_ids": [r["id"] for r in rows if not r["answer"].strip() or r["answer"] == "NA"],
        "generator_accuracy_complete": remaining == 0,
        "ablation_accuracy_complete": all(m["answer_accuracy"] is not None for m in metrics.values()),
        "evaluation_mode": "online" if run.get("hw4_sha256") == digest and remaining == 0 else "exact_input_cache",
    })
    validation_path.write_text(json.dumps(validation, indent=2) + "\n")

    report = f'''# FTEC5660 Homework 4

Retrieval for an equity-research RAG assistant. The five required functions are implemented in `hw4.py`; the provided generator, loaders, runner and scoring code are unchanged.

{status}

## Run

Use Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `DEEPSEEK_API_KEY` in your environment or a private `.env` file, then run:

```bash
python run_online.py
# An existing private configuration can also be used:
python run_online.py --env-file /absolute/path/to/.env
```

This runs the original evaluation, resumes the ablation, and updates the table and analysis in this README. To run only the original evaluator:

```bash
python hw4.py --data-folder public_test --output results.csv
```

Offline checks:

```bash
python ablation.py --offline --output evaluation/ablation_offline
python robustness_check.py
```

`--resume` reuses an answer only when the model, generator prompt, question and complete context match. `--cached-only` performs the same lookup without calling the API and marks missing answers as pending. The cache contains experimental answers; the retrieval index is rebuilt from the supplied corpus on every run.

## Homework 4 solution

### Pipeline

```mermaid
flowchart TD
    A["HTML reports"] --> B["Metadata and table rows"]
    B --> C["Section chunks"]
    C --> D["BM25 index"]
    Q["Question"] --> P["Company, year and report type"]
    P --> F["Filter candidates"]
    D --> F
    F --> S{{"Requested measure supported?"}}
    S -->|Yes| R["Rank and balance up to five chunks"]
    S -->|No| N["Empty retrieval: NOT_FOUND"]
    R --> G["Fixed DeepSeek generator"]
```

The parser reads the company, fiscal year and document type from the document heading and introductory text. Tables become caption plus `row | column: value` lines, preserving printed numbers and units. Section chunks retain complete table rows where possible and repeat short metadata/section headers so that financial rows can be matched to the right company. A lexical BM25 index uses financial token normalization, including `inventory/inventories` and `forecast/estimate`. Query parsing identifies requested companies, including companies absent from the corpus, the requested year and the document type. Metadata filters allow prior-year annual-report columns and forecast years stated in research reports. Requested-field and exact-table boosts prioritize relevant numerical evidence; comparison queries reserve a slot for each company. The support check rejects missing companies, years and requested measures. Retrieval returns at most five original chunks to the fixed generator. The retrieval implementation makes no model calls.

### Experimental setup and results

The public set has 40 documents, 60 questions (46 answerable and 14 unanswerable), and 12 table tests. The provided scoring functions calculate all metrics. Each variant rebuilds its chunks and index. B0 uses BeautifulSoup `get_text()`, `RecursiveCharacterTextSplitter` with 1,500-character chunks and 150-character overlap, and `rank_bm25` top-five retrieval over the whole corpus using lower-cased whitespace tokens. It does not parse questions during retrieval or abstain. BM25 parameters stay at `k1=1.2, b=0.75`.

{chr(10).join(table)}

Each row is measured by the current code. Answer accuracy is shown only when all 60 answers are available; identical-input cached generations are reused. Per-question answers, contexts and metrics are in `evaluation/ablation_online/<variant>/`. Offline retrieval outputs are in `evaluation/ablation_offline/`.

V2 replaces fixed splitting with section-based chunking and repeated table captions. V3 adds metadata/section prefixes to exactly those chunks without changing their boundaries. V4 changes only the IDF formula; both scorers retain the multiplicity of query words. V5 changes token normalization. V6 adds metadata filtering, V7 adds evidence boosts, V8 adds comparison allocation, and V9 adds the support check. Query parsing is scored separately in every row, but its output first affects retrieval in V6.

All 12 tables score 100%, and all 40 documents pass. The final index contains {final['chunks']} chunks, with a maximum of {final['max_chunk_chars']} characters. {final_score}

### Analysis

Table serialization raises recall from {recall('B0')} to {recall('V1')} by attaching each value to its row label and column year. Section splitting without contextual prefixes reduces recall to {recall('V2')}: many financial chunks no longer contain the company name. Restoring company/year/section prefixes raises recall to {recall('V3')}. Changing only IDF moves recall to {recall('V4')}, so the positive-IDF formula does not improve this benchmark. Financial token normalization raises recall to {recall('V5')}.

Metadata filtering raises recall to {recall('V6')} and rejects {pct(metrics['V6']['unanswerable_rejected'])} of unanswerable questions through empty company/year pools. Requested-field and exact-table boosts bring recall to {recall('V7')}. Comparison allocation adds no recall gain on this set because V7 already retrieves all required facts. The final support check raises rejection to {pct(final['unanswerable_rejected'])} while keeping {pct(final['answerable_kept'])} of answerable questions.

### Error analysis and limits

B0 misses q021's two-company cash comparison because its five retrieved chunks do not cover both companies' cash evidence. V6 still misses q054's inventory figure even with the correct company/year filter; the field boost retrieves the needed evidence in V7. Two observed generation errors illustrate why recall alone is insufficient:

{chr(10).join(errors)}

Additional wording checks found false abstentions when `inventories` became `inventory`, and when a forecast question used the noun phrase `revenue forecast` while the source used `estimate`. Shared token normalization now handles both cases. The support check still relies on vocabulary coverage in the candidate pool, so a matching word does not establish every semantic relationship in an unfamiliar question.

{checks}

{runtime}

## Reflection

See [REFLECTION.md](REFLECTION.md).
'''
    (ROOT / "README.md").write_text(report, encoding="utf-8")
    print(f"README refreshed; {remaining} final answers pending.")


if __name__ == "__main__":
    main()
