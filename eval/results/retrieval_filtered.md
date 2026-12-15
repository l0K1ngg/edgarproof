### Retrieval (filtered)

66 answerable questions; filters from gold metadata (oracle planner).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.649 | 0.758 | 0.545 | 0.526 | 0.510 | 25 |
| vector | 0.664 | 0.758 | 0.576 | 0.541 | 0.520 | 22 |
| hybrid | 0.732 | 0.833 | 0.636 | 0.608 | 0.576 | 36 |
| hybrid+rerank | 0.654 | 0.773 | 0.545 | 0.571 | 0.539 | 539 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.783 | 0.848 | 0.712 | 0.540 | 0.565 | 25 |
| vector | 0.778 | 0.833 | 0.727 | 0.554 | 0.567 | 22 |
| hybrid | 0.831 | 0.894 | 0.773 | 0.616 | 0.620 | 36 |
| hybrid+rerank | 0.811 | 0.879 | 0.742 | 0.585 | 0.599 | 539 |

Recall@10 by question type:

| Mode | comparison | multi_hop | single_hop |
| --- | ---: | ---: | ---: |
| bm25 | 0.482 | 0.821 | 0.939 |
| vector | 0.649 | 0.857 | 0.818 |
| hybrid | 0.623 | 0.857 | 0.939 |
| hybrid+rerank | 0.553 | 0.857 | 0.939 |
