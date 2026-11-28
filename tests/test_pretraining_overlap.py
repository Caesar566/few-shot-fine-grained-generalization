"""Check that approximate-image search does not miss nearby hashes."""

import random

from scripts.check_pretraining_overlap import build_tree, nearby


def test_hamming_tree_matches_brute_force():
    rng = random.Random(42)
    rows = [(index, "digest", rng.getrandbits(64)) for index in range(300)]
    tree = build_tree(rows)
    for query in (rows[0][2], rows[100][2], rng.getrandbits(64)):
        for radius in (0, 2, 4, 8):
            actual = {row[0] for row, _ in nearby(tree, query, radius)}
            expected = {row[0] for row in rows if (row[2] ^ query).bit_count() <= radius}
            assert actual == expected
