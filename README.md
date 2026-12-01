# FTEC5660 Homework 4

Retrieval for an equity-research RAG assistant. The five required functions are implemented in `hw4.py`; the provided generator, loaders, runner and scoring code are unchanged.

The final configuration answers 60/60 public questions correctly (100.0%). The ablation table below is generated from the saved evaluation outputs.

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
    F --> S{"Requested measure supported?"}
    S -->|Yes| R["Rank and balance up to five chunks"]
    S -->|No| N["Empty retrieval: NOT_FOUND"]
    R --> G["Fixed DeepSeek generator"]
```

The parser reads the company, fiscal year and document type from the document heading and introductory text. Tables become caption plus `row | column: value` lines, preserving printed numbers and units. Section chunks retain complete table rows where possible and repeat short metadata/section headers so that financial rows can be matched to the right company. A lexical BM25 index uses financial token normalization, including `inventory/inventories` and `forecast/estimate`. Query parsing identifies requested companies, including companies absent from the corpus, the requested year and the document type. Metadata filters allow prior-year annual-report columns and forecast years stated in research reports. Requested-field and exact-table boosts prioritize relevant numerical evidence; comparison queries reserve a slot for each company. The support check rejects missing companies, years and requested measures. Retrieval returns at most five original chunks to the fixed generator. The retrieval implementation makes no model calls.

### Experimental setup and results

The public set has 40 documents, 60 questions (46 answerable and 14 unanswerable), and 12 table tests. The provided scoring functions calculate all metrics. Each variant rebuilds its chunks and index. B0 uses BeautifulSoup `get_text()`, `RecursiveCharacterTextSplitter` with 1,500-character chunks and 150-character overlap, and `rank_bm25` top-five retrieval over the whole corpus using lower-cased whitespace tokens. It does not parse questions during retrieval or abstain. BM25 parameters stay at `k1=1.2, b=0.75`.

| Variant | Change from previous | Recall@5 | Answerable kept | Unanswerable rejected | Answer accuracy |
|---|---|---:|---:|---:|---:|
| B0 | Naive get_text + recursive splitter + rank_bm25 | 28.3% | 100.0% | 0.0% | 46.7% |
| V1 | Add explicit table row/column serialization | 41.3% | 100.0% | 0.0% | 51.7% |
| V2 | Replace fixed chunks with section-based boundaries | 21.7% | 100.0% | 0.0% | 38.3% |
| V3 | Add company/year/section context headers | 78.3% | 100.0% | 0.0% | 81.7% |
| V4 | Replace BM25 scorer with positive-IDF BM25 | 73.9% | 100.0% | 0.0% | 75.0% |
| V5 | Add financial token normalization | 91.3% | 100.0% | 0.0% | 88.3% |
| V6 | Add parsed company/type/year metadata filtering | 93.5% | 100.0% | 71.4% | 95.0% |
| V7 | Add requested-field and exact-table boosts | 100.0% | 100.0% | 71.4% | 100.0% |
| V8 | Reserve evidence slots for each comparison company | 100.0% | 100.0% | 71.4% | 100.0% |
| V9 | Add evidence-support abstention | 100.0% | 100.0% | 100.0% | 100.0% |

Each row is measured by the current code. Answer accuracy is shown only when all 60 answers are available; identical-input cached generations are reused. Per-question answers, contexts and metrics are in `evaluation/ablation_online/<variant>/`. Offline retrieval outputs are in `evaluation/ablation_offline/`.

V2 replaces fixed splitting with section-based chunking and repeated table captions. V3 adds metadata/section prefixes to exactly those chunks without changing their boundaries. V4 changes only the IDF formula; both scorers retain the multiplicity of query words. V5 changes token normalization. V6 adds metadata filtering, V7 adds evidence boosts, V8 adds comparison allocation, and V9 adds the support check. Query parsing is scored separately in every row, but its output first affects retrieval in V6.

All 12 tables score 100%, and all 40 documents pass. The final index contains 910 chunks, with a maximum of 1492 characters. Tasks 1-4 score 75/75 on the public set. The assignment grade uses the private set.

### Analysis

Table serialization raises recall from 28.3% to 41.3% by attaching each value to its row label and column year. Section splitting without contextual prefixes reduces recall to 21.7%: many financial chunks no longer contain the company name. Restoring company/year/section prefixes raises recall to 78.3%. Changing only IDF moves recall to 73.9%, so the positive-IDF formula does not improve this benchmark. Financial token normalization raises recall to 91.3%.

Metadata filtering raises recall to 93.5% and rejects 71.4% of unanswerable questions through empty company/year pools. Requested-field and exact-table boosts bring recall to 100.0%. Comparison allocation adds no recall gain on this set because V7 already retrieves all required facts. The final support check raises rejection to 100.0% while keeping 100.0% of answerable questions.

### Error analysis and limits

B0 misses q021's two-company cash comparison because its five retrieved chunks do not cover both companies' cash evidence. V6 still misses q054's inventory figure even with the correct company/year filter; the field boost retrieves the needed evidence in V7. Two observed generation errors illustrate why recall alone is insufficient:

- V2, q002: the generator returned `1600`; the expected answer is `1574.7`. The answer uses the rounded revenue from the narrative instead of the exact table value.
- V1, q059: the generator returned `Kenji Ferreira`; the expected answer is `William Lambert`. The answer names the later CFO instead of the officer requested for FY2024.

Additional wording checks found false abstentions when `inventories` became `inventory`, and when a forecast question used the noun phrase `revenue forecast` while the source used `estimate`. Shared token normalization now handles both cases. The support check still relies on vocabulary coverage in the candidate pool, so a matching word does not establish every semantic relationship in an unfamiliar question.

`robustness_check.py` passes 484 parsing/retrieval checks, covering polite prefixes, unit wording, employee synonyms, lower-case questions, apostrophes, renamed companies/files, and four inventory/forecast regression cases. It also compares all chunk scores for 60 queries against `rank_bm25` with identical positive IDFs, including repeated query words.

The official run took 6.4 seconds, within the 30-minute limit.

## Reflection

See [REFLECTION.md](REFLECTION.md).
