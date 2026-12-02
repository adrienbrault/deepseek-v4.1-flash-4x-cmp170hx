#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the real chat tokenizer. The parent records only ordinary reference conversations."""
import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from apply import matches

TOOL = {"type": "function", "function": {"name": "count_lines", "description": "Count lines in a file.",
        "parameters": {"type": "object", "properties": {"file": {"type": "string"}}}}}
CALL = {"id": "call_1", "type": "function", "function": {
    "name": "count_lines", "arguments": '{"file":"notes.txt"}'}}
PATH = Path("/usr/local/lib/python3.12/dist-packages")


def exchange(reply):
    return [{"role": "user", "content": "Count the lines."},
            {"role": "assistant", "reasoning_content": "I will read the file.",
             "content": "", "tool_calls": [copy.deepcopy(CALL)]},
            {"role": "tool", "tool_call_id": "call_1", "content": reply}]


def corpus():
    return {
        "normal": ([{"role": "user", "content": "Print the sum of two and three."}], {}),
        "pasted_code": ([{"role": "user", "content": "def greet(name):\n    return 'Hi, ' + name\n"}], {}),
        "reasoning_history": ([{"role": "user", "content": "Add 3 and 4."},
              {"role": "assistant", "reasoning_content": "Three plus four is seven.", "content": "7"},
              {"role": "user", "content": "Double the result."}], {"drop_thinking": False}),
        "structured_tool_call": (exchange("18 lines"), {"tools": [TOOL], "drop_thinking": False}),
    }


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def file_sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def make_renderer(tok):
    # The two chat entry points need the tokenizer, parser config and async helper.
    # No engine, vision tower, network transport, cache or model weights are needed.
    from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
    from vllm.utils.async_utils import make_async
    renderer = object.__new__(DeepseekV41Renderer)
    renderer.tokenizer = tok
    renderer.model_config = SimpleNamespace(enable_prompt_embeds=False, multimodal_config=None,
                                            is_multimodal_model=False, hf_config=SimpleNamespace())
    renderer._apply_chat_template_async = make_async(renderer._apply_chat_template)
    return renderer


def through(renderer, messages, kwargs, *, asynchronous=False):
    from vllm.renderers.params import ChatParams
    params = ChatParams(chat_template_kwargs=kwargs)
    if asynchronous:
        _, prompt = asyncio.run(renderer.render_messages_async(copy.deepcopy(messages), params))
    else:
        _, prompt = renderer.render_messages(copy.deepcopy(messages), params)
    require("prompt_token_ids" in prompt and "prompt" not in prompt,
            "chat renderer returned text instead of authoritative token IDs")
    return prompt["prompt_token_ids"]


def run(args):
    from tokenizers import Tokenizer
    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
    from vllm.tokenizers.deepseek_v41_encoding import IMAGE_PLACEHOLDER
    record_mode = args.record_reference is not None
    require(matches(PATH, "before" if record_mode else "after"), "wrong image source fingerprints")
    tok = DeepseekV41Tokenizer.from_pretrained(str(args.model), local_files_only=True)
    vocab = tok.get_added_vocab()
    renderer = make_renderer(tok)
    clean = {}
    for name, (messages, kw) in corpus().items():
        ids = through(renderer, messages, kw)
        require(ids == tok.apply_chat_template(messages, **kw), f"{name}: renderer/tokenizer disagreement")
        if name == "reasoning_history":
            require(vocab["<think>"] in ids and vocab["</think>"] in ids
                    and "Three plus four is seven." in tok.decode(ids, skip_special_tokens=False),
                    "ordinary reasoning history is absent")
        if name == "structured_tool_call":
            require(vocab["｜DSML｜"] in ids and 'name="count_lines"' in tok.decode(ids, skip_special_tokens=False),
                    "ordinary structured tool call is absent")
        clean[name] = {"length": len(ids), "sha256": digest(ids)}
    reference = {"tokenizer_sha256": file_sha(args.model / "tokenizer.json"), "clean_prompts": clean}
    if record_mode:
        args.record_reference.write_text(json.dumps(reference, indent=2) + "\n")
        return {"ordinary_parent_reference": reference}
    require(reference == json.loads(args.reference.read_text()), "ordinary conversation IDs changed from the parent")
    tok_spec = json.loads((args.model / "tokenizer.json").read_text())
    tok_spec.update(added_tokens=[], padding=None, truncation=None)
    plain = Tokenizer.from_str(json.dumps(tok_spec))
    added_ids = set(vocab.values())

    def symbols(ids):
        return [i for i in ids if i in added_ids]

    def assert_literal(messages, clean_messages, kwargs=None):
        kw = {"drop_thinking": False, **(kwargs or {})}
        ids = through(renderer, messages, {**kw, "tokenize": False})
        require(ids == through(renderer, messages, {**kw, "tokenize": False}, asynchronous=True),
                "sync and async chat rendering differ")
        require(symbols(ids) == symbols(through(renderer, clean_messages, kw)),
                "literal text changed the structural token sequence")
        require(tok.decode(ids, skip_special_tokens=False) ==
                tok.apply_chat_template(messages, tokenize=False, **kw), "decoded prompt text changed")
        return ids

    require(IMAGE_PLACEHOLDER in vocab and "<think>" in vocab, "missing model vocabulary controls")
    # Text a user might paste from tokenizer docs or a source file.
    text = f"IMAGE_PLACEHOLDER = '{IMAGE_PLACEHOLDER}'\nthinking_tag = '<think>'"
    msgs = lambda t: [{"role": "user", "content": t}]
    ids = assert_literal(msgs(text), msgs("some source text"))
    ordinary = plain.encode(text, add_special_tokens=False).ids
    require(any(ids[i:i + len(ordinary)] == ordinary for i in range(len(ids) - len(ordinary) + 1)),
            "pasted user file did not use the literal BPE IDs")
    assert_literal(exchange(text), exchange("some source text"), {"tools": [TOOL]})
    assert_literal([{"role": "user", "content": [{"type": "text", "text": text}]}], msgs("some source text"))
    history, kwargs = corpus()["reasoning_history"]
    changed = copy.deepcopy(history)
    changed[1]["reasoning_content"] += f" A source file mentioned {IMAGE_PLACEHOLDER}."
    assert_literal(changed, history, kwargs)
    # A real image content part independently creates exactly one structured ID.
    # This boundary test checks the renderer's model-specific multimodal template;
    # no external URL is opened and no visual encoder or pixel processor runs.
    from PIL import Image
    image_item = {"type": "image_pil", "image_pil": Image.new("RGB", (2, 2), "white")}
    image_msg = [{"role": "user", "content": [{"type": "text", "text": text}, image_item]}]
    mixed, order = renderer._apply_chat_template(messages=image_msg, tokenize=False)
    require(order == [0] and mixed.count(vocab[IMAGE_PLACEHOLDER]) == 1, "image placeholder count or order differs")
    image_only, order = renderer._apply_chat_template(messages=[{"role": "user", "content": [image_item]}])
    require(order == [0] and symbols(mixed) == symbols(image_only), "literal image markup affected media structure")
    return {"passing": ["ordinary parent/child ID equality", "code", "text parts", "tool result",
                        "historical reasoning", "structured DSML", "literal and structured image",
                        "sync and async renderer IDs"], **reference}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/model"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record-reference", type=Path)
    mode.add_argument("--reference", type=Path)
    print(json.dumps(run(p.parse_args()), indent=2))
