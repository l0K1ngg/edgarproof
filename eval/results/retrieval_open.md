### Retrieval (open corpus)

114 answerable questions; filters off (open corpus).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.455 | 0.509 | 0.404 | 0.287 | 0.303 | 6 |
| vector | 0.415 | 0.482 | 0.351 | 0.309 | 0.297 | 27 |
| hybrid | 0.526 | 0.588 | 0.465 | 0.373 | 0.367 | 18 |
| hybrid+rerank | 0.558 | 0.623 | 0.500 | 0.377 | 0.388 | 546 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.547 | 0.605 | 0.491 | 0.301 | 0.337 | 6 |
| vector | 0.560 | 0.614 | 0.509 | 0.328 | 0.351 | 27 |
| hybrid | 0.648 | 0.702 | 0.596 | 0.389 | 0.415 | 18 |
| hybrid+rerank | 0.671 | 0.719 | 0.623 | 0.390 | 0.428 | 546 |

Numeric questions: a top-k chunk of the right filing contains the XBRL value:

| Mode | Value hit@5 | Value hit@10 |
| --- | ---: | ---: |
| bm25 | 0.429 | 0.500 |
| vector | 0.357 | 0.536 |
| hybrid | 0.607 | 0.750 |
| hybrid+rerank | 0.750 | 0.786 |

Recall@10 by question type:

| Mode | comparison | multi_hop | numeric | single_hop |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 0.333 | 0.429 | 0.250 | 0.811 |
| vector | 0.623 | 0.714 | 0.107 | 0.736 |
| hybrid | 0.596 | 0.607 | 0.321 | 0.849 |
| hybrid+rerank | 0.579 | 0.607 | 0.429 | 0.849 |
