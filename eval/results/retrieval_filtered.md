### Retrieval (filtered)

114 answerable questions; filters from gold metadata (oracle planner).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.648 | 0.711 | 0.588 | 0.487 | 0.479 | 21 |
| vector | 0.595 | 0.649 | 0.544 | 0.462 | 0.428 | 19 |
| hybrid | 0.711 | 0.772 | 0.649 | 0.568 | 0.532 | 40 |
| hybrid+rerank | 0.721 | 0.789 | 0.658 | 0.601 | 0.584 | 856 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.743 | 0.781 | 0.702 | 0.498 | 0.522 | 21 |
| vector | 0.735 | 0.763 | 0.711 | 0.478 | 0.479 | 19 |
| hybrid | 0.806 | 0.842 | 0.772 | 0.576 | 0.578 | 40 |
| hybrid+rerank | 0.833 | 0.868 | 0.798 | 0.612 | 0.629 | 856 |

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
| bm25 | 0.482 | 0.821 | 0.536 | 0.925 |
| vector | 0.649 | 0.893 | 0.536 | 0.830 |
| hybrid | 0.623 | 0.857 | 0.679 | 0.925 |
| hybrid+rerank | 0.553 | 0.821 | 0.821 | 0.943 |
