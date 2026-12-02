"""Public HTTP generation context, measured after rendering and media expansion."""
from vllm.exceptions import VLLMValidationError

API_MAX_TOKENS = 524288


def api_limit(engine_limit):
    return min(engine_limit, API_MAX_TOKENS)


def remaining(limit, prompt_len, explicit_output):
    room = limit - prompt_len
    if room < 1:
        raise VLLMValidationError(
            f"API context limit is {limit} tokens. A prompt of {prompt_len} tokens "
            "leaves no room for generation.", parameter="input_tokens", value=prompt_len,
        )
    if explicit_output is not None and explicit_output > room:
        raise VLLMValidationError(
            f"API context limit is {limit} tokens. A prompt of {prompt_len} tokens "
            f"and requested output of {explicit_output} total {prompt_len + explicit_output}.",
            parameter="max_tokens", value=explicit_output,
        )
    return room


def model_cards(payload):
    for model in payload["data"]:
        model["max_model_len"] = api_limit(model.get("max_model_len") or API_MAX_TOKENS)
    return payload
