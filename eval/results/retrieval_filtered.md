### Retrieval (filtered)

114 answerable questions; filters from gold metadata (oracle planner).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.626 | 0.693 | 0.561 | 0.473 | 0.479 | 22 |
| vector | 0.577 | 0.632 | 0.526 | 0.443 | 0.436 | 25 |
| hybrid | 0.667 | 0.728 | 0.605 | 0.531 | 0.518 | 41 |
| hybrid+rerank | 0.712 | 0.781 | 0.649 | 0.553 | 0.556 | 558 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.725 | 0.763 | 0.684 | 0.483 | 0.520 | 22 |
| vector | 0.696 | 0.728 | 0.667 | 0.457 | 0.480 | 25 |
| hybrid | 0.753 | 0.789 | 0.719 | 0.539 | 0.558 | 41 |
| hybrid+rerank | 0.816 | 0.851 | 0.781 | 0.562 | 0.595 | 558 |

Numeric questions: a top-k chunk of the right filing contains the XBRL value:

| Mode | Value hit@5 | Value hit@10 |
| --- | ---: | ---: |
| bm25 | 0.571 | 0.679 |
| vector | 0.536 | 0.821 |
| hybrid | 0.821 | 0.893 |
| hybrid+rerank | 0.964 | 0.964 |

Recall@10 by question type:

| Mode | comparison | multi_hop | numeric | single_hop |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 0.482 | 0.821 | 0.429 | 0.943 |
| vector | 0.649 | 0.857 | 0.357 | 0.849 |
| hybrid | 0.623 | 0.857 | 0.464 | 0.925 |
| hybrid+rerank | 0.553 | 0.821 | 0.750 | 0.943 |
