"""Broken-vessel benchmark: break clean masks in known ways and keep an answer key."""

from conductor.benchmark.case import AnswerKey, make_case, true_reference
from conductor.benchmark.faults import (
    Fault,
    add_gap,
    add_narrowed_gap,
    add_occlusion,
    add_stray_piece,
    remove_branch,
    swap_sides,
)

__all__ = [
    "AnswerKey",
    "Fault",
    "add_gap",
    "add_narrowed_gap",
    "add_occlusion",
    "add_stray_piece",
    "make_case",
    "remove_branch",
    "swap_sides",
    "true_reference",
]
