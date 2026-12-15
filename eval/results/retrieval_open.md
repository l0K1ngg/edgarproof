### Retrieval (open corpus)

66 answerable questions; filters off (open corpus).

| Mode | Recall@5 | Hit@5 | Evidence hit@5 | MRR@5 | nDCG@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.482 | 0.576 | 0.394 | 0.305 | 0.311 | 10 |
| vector | 0.475 | 0.591 | 0.364 | 0.378 | 0.354 | 193 |
| hybrid | 0.566 | 0.667 | 0.470 | 0.435 | 0.413 | 192 |
| hybrid+rerank | 0.538 | 0.652 | 0.424 | 0.388 | 0.375 | 767 |

| Mode | Recall@10 | Hit@10 | Evidence hit@10 | MRR@10 | nDCG@10 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.573 | 0.682 | 0.470 | 0.321 | 0.348 | 10 |
| vector | 0.679 | 0.773 | 0.591 | 0.403 | 0.429 | 193 |
| hybrid | 0.740 | 0.833 | 0.652 | 0.457 | 0.477 | 192 |
| hybrid+rerank | 0.682 | 0.773 | 0.591 | 0.404 | 0.428 | 767 |

Recall@10 by question type:

| Mode | comparison | multi_hop | single_hop |
| --- | ---: | ---: | ---: |
| bm25 | 0.333 | 0.393 | 0.788 |
| vector | 0.623 | 0.714 | 0.697 |
| hybrid | 0.596 | 0.607 | 0.879 |
| hybrid+rerank | 0.579 | 0.571 | 0.788 |
