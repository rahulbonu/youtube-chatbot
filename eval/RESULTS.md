# Evaluation results

Appended by `python eval/run_eval.py`. Newest first.

`chunks` is how much context the model receives; `neg chunks` is how
much it receives for a question the video does not answer, where
lower is better. `ts valid` is the share of cited timestamps that
really appeared in the retrieved text (`--answers` runs only).

| when | label | questions | hit | recall@3 | MRR | chunks | neg chunks | ts valid | changed |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03 19:38 | BM25 reranking of the top 5 | 50 | 100% | 98% | 0.875 | 6.4 | 3.0 | - | rerank None->True, rerank_depth None->5, rerank_weight None->0.5, phrase_weight None->0.0 |
| 2026-12-02 19:17 | whole-video routing | 50 | 100% | 100% | 0.847 | 6.2 | 2.9 | - | same settings |
| 2026-12-02 19:13 | k=8 for multi-passage questions | 50 | 100% | 100% | 0.847 | 6.2 | 2.9 | - | k 4->8 |
| 2026-12-02 19:11 | with hard cases | 50 | 100% | 100% | 0.847 | 4.4 | 2.4 | - | same settings |
| 2026-12-02 19:00 | tuned + answer check | 50 | 100% | 100% | 0.847 | 4.4 | 2.4 | 100% (32) | same settings |
| 2026-12-02 18:55 | tuned from sweep | 50 | 100% | 100% | 0.847 | 4.4 | 2.4 | - | min_semantic 0.25->0.65, expand_top_n 3->1, k 6->4 |
| 2026-12-02 18:55 | baseline (before tuning) | 50 | 100% | 100% | 0.847 | 7.2 | 6.2 | - | first run |

## Settings in the latest run

```
semantic_weight    = 0.7
lexical_weight     = 0.3
score_floor        = 0.6
min_semantic       = 0.65
neighbour_radius   = 1
expand_top_n       = 1
max_chunks         = 10
k                  = 8
rerank             = True
rerank_depth       = 5
rerank_weight      = 0.5
phrase_weight      = 0.0
```
