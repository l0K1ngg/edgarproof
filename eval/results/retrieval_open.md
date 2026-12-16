### Retrieval (open corpus)

114 answerable questions; filters off (open corpus).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.477 | 0.526 | 0.430 | 0.338 | 0.317 | 7 |
| vector | 0.437 | 0.509 | 0.368 | 0.344 | 0.313 | 22 |
| hybrid | 0.539 | 0.605 | 0.474 | 0.421 | 0.385 | 20 |
| hybrid+rerank | 0.607 | 0.667 | 0.553 | 0.451 | 0.428 | 577 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.560 | 0.614 | 0.509 | 0.351 | 0.356 | 7 |
| vector | 0.582 | 0.632 | 0.535 | 0.362 | 0.362 | 22 |
| hybrid | 0.705 | 0.763 | 0.649 | 0.442 | 0.439 | 20 |
| hybrid+rerank | 0.715 | 0.763 | 0.667 | 0.464 | 0.474 | 577 |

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
| bm25 | 0.333 | 0.464 | 0.321 | 0.792 |
| vector | 0.623 | 0.750 | 0.250 | 0.698 |
| hybrid | 0.596 | 0.643 | 0.464 | 0.887 |
| hybrid+rerank | 0.579 | 0.607 | 0.571 | 0.868 |
