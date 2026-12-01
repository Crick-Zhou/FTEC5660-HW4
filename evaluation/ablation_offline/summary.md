| Variant | Change from previous | Recall@5 | Answerable kept | Unanswerable rejected | Answer accuracy |
|---|---|---:|---:|---:|---:|
| B0 | Naive get_text + recursive splitter + rank_bm25 | 28.3% | 100.0% | 0.0% | NA (not measured) |
| V1 | Add explicit table row/column serialization | 41.3% | 100.0% | 0.0% | NA (not measured) |
| V2 | Replace fixed chunks with section-based boundaries | 21.7% | 100.0% | 0.0% | NA (not measured) |
| V3 | Add company/year/section context headers | 78.3% | 100.0% | 0.0% | NA (not measured) |
| V4 | Replace BM25 scorer with positive-IDF BM25 | 73.9% | 100.0% | 0.0% | NA (not measured) |
| V5 | Add financial token normalization | 91.3% | 100.0% | 0.0% | NA (not measured) |
| V6 | Add parsed company/type/year metadata filtering | 93.5% | 100.0% | 71.4% | NA (not measured) |
| V7 | Add requested-field and exact-table boosts | 100.0% | 100.0% | 71.4% | NA (not measured) |
| V8 | Reserve evidence slots for each comparison company | 100.0% | 100.0% | 71.4% | NA (not measured) |
| V9 | Add evidence-support abstention | 100.0% | 100.0% | 100.0% | NA (not measured) |

Each row changes one component relative to the preceding row. V2 changes chunk boundaries;
V3 adds context headers without moving those boundaries. V4 isolates the IDF formula;
V5 changes tokenization separately. All other hyperparameters are held fixed.
V3 and V4 both count repeated query tokens, as in rank_bm25.
Parser accuracy is a separate diagnostic; B0/V1/V2/V3 retrieval never invokes query parsing.
Offline runs do not call the generator, and answer accuracy is not inferred from retrieval recall.
Missing answers and generator errors leave aggregate answer accuracy unreported.
With --resume, a cached answer is reused only for an identical model, prompt, question and context.
