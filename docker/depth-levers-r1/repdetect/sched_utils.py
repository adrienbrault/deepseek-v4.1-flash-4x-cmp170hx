# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import logging
import os
from collections.abc import Sequence

from vllm.sampling_params import RepetitionDetectionParams
from vllm.v1.request import Request, RequestStatus

logger = logging.getLogger(__name__)


def _parse_default_repetition_detection(
    raw: str | None,
) -> RepetitionDetectionParams | None:
    """Parse VLLM_DSV41_REPETITION_DETECTION='min,max,count' (e.g. '2,32,16')."""
    if not raw:
        return None
    val = raw.strip().lower()
    if val in ("0", "off", "false", "none"):
        return None
    try:
        parts = [int(p.strip().split(":")[-1]) for p in val.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("expected 3 comma-separated integers: min,max,count")
        min_p, max_p, min_c = parts
        if max_p <= 0:
            return None
        return RepetitionDetectionParams(
            min_pattern_size=min_p,
            max_pattern_size=max_p,
            min_count=min_c,
        )
    except Exception as exc:
        logger.warning(
            "Ignoring invalid VLLM_DSV41_REPETITION_DETECTION=%r: %s", raw, exc
        )
        return None


_DEFAULT_REPETITION_DETECTION: RepetitionDetectionParams | None = (
    _parse_default_repetition_detection(os.environ.get("VLLM_DSV41_REPETITION_DETECTION"))
)


def _has_repeating_pattern(
    token_ids: Sequence[int],
    pattern_len: int,
    repetition_min_count: int,
) -> bool:
    """Check if the tail of token_ids contains a repeating pattern.

    Compares the last pattern_len tokens against the preceding
    (repetition_min_count - 1) repetitions of the same length.
    """
    for n in range(1, pattern_len + 1):
        target_token = token_ids[-n]
        for m in range(1, repetition_min_count):
            if token_ids[-(pattern_len * m + n)] != target_token:
                return False
    return True


def check_sequence_repetition(
    token_ids: Sequence[int],
    params: RepetitionDetectionParams,
) -> bool:
    """Check if a sequence of token IDs has a repetition pattern.

    Args:
        token_ids: List of token IDs
        params: Repetition detection parameters.

    Returns:
        True if a repetition pattern is found, False otherwise.

    """
    max_pattern_size = params.max_pattern_size
    min_pattern_size = params.min_pattern_size
    min_count = params.min_count

    if min_pattern_size <= 0:
        min_pattern_size = 1

    if max_pattern_size <= 0 or min_count < 2 or min_pattern_size > max_pattern_size:
        return False

    for pattern_len in range(
        min_pattern_size,
        max_pattern_size + 1,
    ):
        if pattern_len * min_count > len(token_ids):
            return False

        if _has_repeating_pattern(token_ids, pattern_len, min_count):
            return True

    return False


def remove_all(lst: list, items_to_remove: set) -> list:
    """Remove all items from a list that are in the items_to_remove set.

    This method optimizes for the common case of removing a single item,
    falling back to list comprehension for multiple items.

    Args:
        lst: The list to remove items from
        items_to_remove: Set of items to remove

    Returns:
        Either the modified original list (for single item removal) or
        a new list (for multiple item removal). Callers should use the
        returned value.

    Note:
        For single item removal, this modifies the original list in-place
        and returns it. For multiple items, it creates and returns a new list.

    """
    if not items_to_remove:
        return lst

    if len(items_to_remove) == 1:
        # Fast path for single item removal (most common case)
        item = next(iter(items_to_remove))
        with contextlib.suppress(ValueError):
            lst.remove(item)
        return lst
    # For multiple items, use list comprehension
    return [item for item in lst if item not in items_to_remove]


def check_stop(request: Request, max_model_len: int) -> bool:
    assert not request.pooling_params

    sampling_params = request.sampling_params
    assert sampling_params is not None

    last_token_id = request.output_token_ids[-1]
    if last_token_id == sampling_params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    if last_token_id in (sampling_params.stop_token_ids or ()):
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True

    if (
        request.num_tokens >= max_model_len
        or request.num_output_tokens >= request.max_tokens
    ):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True

    # Note(arpera):
    # Order of checks is important for min_tokens
    # If you decide to change the order, first look at these PRs please:
    # 47489, 49521, and 51299
    # These PRs show some reasoning about the order of checks
    if request.num_output_tokens < sampling_params.min_tokens:
        return False

    repetition_detection = sampling_params.repetition_detection
    if repetition_detection is None:
        repetition_detection = _DEFAULT_REPETITION_DETECTION
    if repetition_detection is not None and (
        check_sequence_repetition(
            request.output_token_ids,
            repetition_detection,
        )
    ):
        logger.warning(
            "DSV41_REPETITION_DETECTED request_id=%s output_tokens=%d "
            "pattern=%d..%d min_count=%d",
            getattr(request, "request_id", "?"),
            len(request.output_token_ids),
            repetition_detection.min_pattern_size,
            repetition_detection.max_pattern_size,
            repetition_detection.min_count,
        )
        request.status = RequestStatus.FINISHED_REPETITION
        request.stop_reason = "repetition_detected"
        return True

    return False
