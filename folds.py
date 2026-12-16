"""Validation fold numbers in canonical subject order, without participant IDs.

The digest checks ordered labels and original retained window indices. A different
cohort or preprocessing pipeline must explicitly supply its own fold assignments.
"""

PAPER_FOLDS = {
    "modma": (
        1, 3, 5, 5, 2, 3, 1, 2, 1, 3, 3, 3, 5, 1, 1, 2, 2, 4, 2, 4,
        4, 3, 2, 1, 4, 5, 3, 4, 4, 1, 4, 5, 2, 2, 5, 1, 3, 1, 1, 1,
        5, 2, 4, 4, 5, 3, 3, 2, 5,
    ),
    "padic": (
        2, 4, 1, 4, 3, 5, 2, 2, 2, 3, 4, 1, 5, 4, 1, 5, 2, 1, 1, 5,
        3, 2, 2, 4, 5, 3, 4, 2, 5, 1, 4, 5, 3, 3, 4, 1, 3, 5, 3, 5,
        1, 4, 3, 4, 1, 3, 5, 5, 3, 3, 4, 5, 5, 1, 1, 2, 4, 1, 2, 4,
        1, 3, 4, 2, 4, 1, 5, 2, 3, 1, 3, 1, 2, 1, 5, 5, 4, 2, 2, 4,
        4, 3, 2, 4, 2, 3, 2, 3, 1, 2, 2, 5, 5, 4, 5, 5, 2, 5, 5, 1,
        4, 2, 3, 3, 3, 3, 3, 1, 4, 5, 4, 1, 1, 2, 2, 1, 1, 3, 4, 3,
        2, 1, 1, 4,
    ),
}

WINDOW_DIGESTS = {
    "modma": "af02b950529a042260bbae5ffb564fa5e68b4eed2659f8acad2d44b538eadd97",
    "padic": "23d9693badc83eed27af1f7a0320dfdb79b3f47bad03665993fcb5bb3fdecf3a",
}
