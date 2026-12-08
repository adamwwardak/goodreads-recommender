# Goodreads Recommender

**Spark pipeline and modeling lead · Two-person NYU graduate team · DS-GA 1004 Big Data, Spring 2026**

We built book recommenders on 228 million Goodreads reading interactions and found pairs of books that share nearly the same readers. I built the Spark pipeline, ran it on NYU's shared Dataproc cluster, and built a Dataproc-style Hadoop cluster in Docker so the heavier experiments could run locally on the same YARN scheduler and HDFS layout. The best model, implicit-feedback ALS at rank 300 with ratings folded into its confidence weights, placed each user's held-out book in their top 100 for 42.1 percent of users. The popularity baseline managed 16.9 percent.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![PySpark](https://img.shields.io/badge/PySpark-E25A1C?style=flat&logo=apachespark&logoColor=white) ![Spark MLlib](https://img.shields.io/badge/Spark%20MLlib-E25A1C?style=flat&logo=apachespark&logoColor=white) ![Hadoop HDFS and YARN](https://img.shields.io/badge/Hadoop%20HDFS%20and%20YARN-66CCFF?style=flat&logo=apachehadoop&logoColor=white) ![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?style=flat&logo=docker&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-3C3C3C?style=flat) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) ![Polars](https://img.shields.io/badge/Polars-CD792C?style=flat&logo=polars&logoColor=white)

![Test hit@100 rising from 0.322 at ALS rank 40 to 0.412 at rank 300, with the combined model at 0.421 and the popularity baseline at 0.169](public/assets/rank-sweep.webp)

*Implicit ALS improved at every rank tested, and the curve had not flattened at rank 300, where local compute and time limits ended the sweep. Explicit ALS trained on star ratings alone recovered the held-out book for 0.6 percent of users.*

| Project data | Count |
| --- | ---: |
| Interactions | 228,648,342 |
| Evaluated users | 766,036 |
| Training interactions | 225,420,087 |
| Books in the implicit model | 224,255 |
| Reranker candidate rows | 705 million |

[Pipeline architecture](#pipeline-architecture) · [Tech stack](#tech-stack)

## Contributions

I built the Spark pipeline, ran it on NYU Dataproc, built and ran the local cluster, diagnosed the models, wrote the analysis in the report, and curated the final scripts. Matas Griskaitis drafted the final report and validated the scripts in parallel. We reviewed the code and results together and made the final modeling decisions from the measured validation and test outputs.

## Pipeline architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Goodreads interactions · 228,648,342 rows in a 4.0 GB CSV               │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ explicit schemas
┌────────────────────────────────────▼────────────────────────────────────┐
│ Parquet on HDFS · 977.7 MB, about 4:1 smaller                           │
│ ├── Duplicate audit · 0 repeated user-book pairs                        │
│ └── User-preserving leave-one-out split · seed 1004                     │
│     766,036 evaluated users · 225,420,087 training rows                 │
│     one validation and one test book per user                           │
└──────────┬─────────────────────────┬─────────────────────────┬──────────┘
           │                         │                         │
┌──────────▼──────────┐   ┌──────────▼──────────┐   ┌──────────▼──────────┐
│ Market segmentation │   │ Recommenders        │   │ Reranking           │
│ ├── CountVectorizer │   │ ├── Popularity      │   │ ├── 705M candidates │
│ ├── MinHashLSH      │   │ ├── Explicit ALS    │   │ ├── Graph residual  │
│ │   8 hash tables   │   │ ├── Implicit ALS    │   │ ├── LightGCN on GPU │
│ └── Jaccard ≥ 0.8   │   │ │   rank 40 to 300  │   │ └── LambdaRank      │
│     top 100 pairs   │   │ └── Combined ALS    │   │     blend           │
└─────────────────────┘   └──────────┬──────────┘   └──────────┬──────────┘
                                     │                         │
┌────────────────────────────────────▼─────────────────────────▼──────────┐
│ Recommender evaluation · top 100 per user, books already read removed   │
│ hit@100 · NDCG@100 · MAP · catalog coverage · popularity share          │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────┐   ┌──────────────────────────────────┐
│ Local Dataproc-style cluster     │   │ NYU Dataproc                     │
│ Docker Compose on a workstation  │   │ Shared teaching cluster          │
│ ├── HDFS NameNode and DataNode   │   │ ├── Spark 3.5.3 on YARN          │
│ ├── YARN ResourceManager         │   │ ├── Batched evaluation           │
│ │   and NodeManager              │   │ │   in 20 resumable batches      │
│ ├── Spark 3.5.8 client, Jupyter  │   │ ├── ALS factors saved to HDFS    │
│ └── Spark History Server         │   │ └── Ranks 100 to 150 validated   │
└──────────────────────────────────┘   └──────────────────────────────────┘
              Same spark-submit jobs and scripts on both clusters
```

The three CSV files were converted to Parquet with explicit schemas, which cut the interaction table from 4.0 GB to 977.7 MB. An audit of the full table found no repeated user-book pairs, so the pipeline has no deduplication step. Every popularity ranking, model feature, and filter was computed from training data only.

## Evaluation design

Splitting individual rows at random would scatter one reader's history across training and evaluation and leave some evaluated users with nothing to learn from. We kept each reader together. Users with at least five read books each gave up one read book for validation and a different one for test, and kept everything else for training. Each model ranked 100 books per user after removing the books that user had already read, and the main metric is whether the held-out book appears in that list. NDCG and MAP add how high it ranked. The interaction table has no timestamps, so the holdout is random within each user and cannot follow reading order.

## Results

| Model | Test hit@100 | Test NDCG@100 | Test MAP |
| --- | ---: | ---: | ---: |
| Popularity baseline | 0.169 | 0.054 | 0.028 |
| Explicit ALS, rank 80 | 0.006 | 0.002 | 0.001 |
| Implicit ALS, rank 300 | 0.412 | **0.161** | **0.101** |
| Combined ALS, rank 300, w = 1.0 | **0.421** | 0.159 | 0.097 |

Explicit ALS predicted star ratings well, with an RMSE of 0.82 on 20.6 million held-out ratings, but it was the weakest recommender. Ratings exist for fewer than half the interactions and measure how much a reader liked a book, which says little about which book they read next. Implicit ALS treats reading and reviewing as evidence of interest, with more confidence for stronger signals, and it lifted hit@100 by 143 percent over popularity.

The combined model adds rating strength to that confidence as `is_read + 0.5 × is_reviewed + w × max(rating − 3, 0)`, so four- and five-star ratings raise confidence without replacing the read and review signal. At rank 200, heavier rating weight raised hit@100 and lowered NDCG and MAP, and at rank 300 the combined model led on hit@100 while pure implicit ALS led on NDCG and MAP. The rating term helps the model find the held-out book more often, and pure implicit ALS ranks it higher when both find it.

## Market segmentation

Two books occupy the same market position when the same people read them, which we measured as the Jaccard similarity of their reader sets. Comparing all pairs of 223,588 books is infeasible, so each book's readers became a sparse binary vector and MinHashLSH with 8 hash tables returned candidate pairs with similarity of at least 0.8. The top 100 pairs fall between 0.966 and 1.000. Spot checks on Goodreads showed that the highest pairs are numbered volumes of the same series, such as The Walking Dead graphic novels, whose reader sets are nearly identical. The method is correct under the assignment's definition, and a same-series filter would surface overlap between different works.

## Reranking ceiling

Beyond the required models, I tested whether a second-stage reranker could improve on ALS. I exported the top 1,000 ALS candidates for every user, 705 million rows written to HDFS in 20 batches, and trained a graph-neighborhood residual and a LightGBM LambdaRank model with features from a LightGCN embedding trained on the full user-book graph on a 24 GB GPU.

![Rerankers reach about 0.40 hit@100 while the held-out book appears in the candidate pool for 0.626 of users at 1,000 candidates and 0.724 at 3,000](public/assets/reranker-ceiling.webp)

*Reranker results use a separate protocol from the full-catalog results above, so the ALS baseline here is ALS ordering inside the exported candidate pool.*

Three different rerankers converged near 0.40 hit@100 although the held-out book sat somewhere in the 1,000 candidates for 62.6 percent of users. Widening the pool to 3,000 candidates raised that share to 72.4 percent but added only 0.002 to hit@100. The limit was moving deep-tail candidates into the top 100, and the larger ALS rank was the change that improved results.

## Local cluster

NYU Dataproc is a shared teaching cluster, so we validated the core pipeline there and moved the large experiments to a local cluster built to behave the same way. It ran HDFS, YARN, a Spark client with Jupyter, and the Spark History Server in Docker Compose on Hadoop 3.3.6, Java 11, and Spark 3.5.8, against Dataproc's Spark 3.5.3. Running YARN locally kept the spark-submit commands, scheduling, shuffles, and memory failures close to the cluster's. Results matched where both ran. The popularity baseline scored 0.1694 locally and 0.1688 on NYU, explicit-ALS RMSE matched within 0.0001, and implicit ALS at rank 150 scored 0.388 locally and 0.387 on NYU.

Long jobs on the shared cluster failed from lost executors and an HDFS namespace quota, so I saved trained ALS factors to HDFS and split evaluation into 20 batches that each wrote their own results. An interrupted job resumed from the completed batches without retraining.

## Code sample

The [holdout sample](examples/holdout.py) reproduces the split rules and the single-item metrics in plain Python. The [seven tests](examples/test_holdout.py) check that light readers are left out, that the validation and test books differ and are missing from training, that the split is reproducible from its seed, that NDCG and average precision follow the held-out book's position, and that books already read are removed before ranking.

```sh
python -m unittest discover -s examples
```

## Tech stack

| Area | Tools | Role |
| --- | --- | --- |
| Storage and compute | Hadoop 3.3.6 HDFS and YARN, Spark 3.5 | Parquet storage and distributed jobs on NYU Dataproc and the local cluster |
| Modeling | PySpark, Spark MLlib ALS, MinHashLSH, CountVectorizer | Recommenders and market segmentation |
| Evaluation | Spark RankingMetrics, NumPy, pandas | hit@100, NDCG@100, MAP, coverage, and RMSE |
| Reranking | LightGBM LambdaRank, PyTorch LightGCN on ROCm, Polars | Second-stage experiments on the candidate export |
| Environment | Docker Compose, Java 11, Jupyter, Spark History Server | Local Dataproc-style cluster |

The Goodreads data comes from the UCSD Book Graph release (Wan and McAuley, 2018) and is not included.
