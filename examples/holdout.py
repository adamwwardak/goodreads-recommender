"""User-preserving holdout split and single-item ranking metrics.

The Spark pipeline applies this logic to 228 million interactions with window
functions. This version runs on plain Python lists so the rules can be read
and tested without a cluster.
"""

import math
import random


def build_split(interactions, min_reads=5, seed=1004):
    """Split (user, book, is_read) rows into training rows and per-user validation and test books.

    Only users with at least min_reads read books are evaluated. Each one gives
    up two different read books, one for validation and one for test, and keeps
    every other interaction for training, so no evaluated user arrives at
    evaluation without a history.
    """
    reads = {}
    for user, book, is_read in interactions:
        if is_read:
            reads.setdefault(user, []).append(book)

    rng = random.Random(seed)
    validation, test = {}, {}
    for user in sorted(reads):
        books = sorted(reads[user])
        if len(books) < min_reads:
            continue
        first, second = rng.sample(books, 2)
        validation[user], test[user] = first, second

    held_out = {(u, b) for u, b in validation.items()} | {(u, b) for u, b in test.items()}
    train = [row for row in interactions if row[0] in validation and (row[0], row[1]) not in held_out]
    return train, validation, test


def single_item_metrics(ranked, truth, k=100):
    """Return hit, NDCG, and average precision at k for one user with one held-out book.

    With a single relevant book the ideal ranking puts it first, so NDCG reduces
    to 1 / log2(position + 1) and average precision to 1 / position.
    """
    top = ranked[:k]
    if truth not in top:
        return {"hit": 0.0, "ndcg": 0.0, "ap": 0.0}
    position = top.index(truth) + 1
    return {"hit": 1.0, "ndcg": 1.0 / math.log2(position + 1), "ap": 1.0 / position}


def recommend_unseen(scores, seen, k=100):
    """Rank books by score and drop the ones the user already has in training."""
    ranked = sorted(scores, key=lambda book: scores[book], reverse=True)
    return [book for book in ranked if book not in seen][:k]
