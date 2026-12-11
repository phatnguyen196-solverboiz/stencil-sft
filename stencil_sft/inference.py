"""Run the same greedy decoder on a supplied request and optionally constrain syntax."""

from itertools import product

from .adapter import lora, restore_adapter
from .corpus import FINISH_WORDS, INK_WORDS, PREP_WORDS, parse, request_messages
from .experiment import MAX_NEW_TOKENS, generate_prompts, inspect_adapter


def grammar_prefixes(tokenizer):
    """Map each token prefix to possible successors, including the exact stopping token."""
    prefixes = {}
    for parts in product(sorted(PREP_WORDS), sorted(INK_WORDS), sorted(FINISH_WORDS)):
        tokens = tokenizer(" ".join(parts), add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        if len(tokens) > MAX_NEW_TOKENS or tokenizer.eos_token_id in tokens[:-1]:
            raise ValueError("The program vocabulary is incompatible with this decoder.")
        for index, successor in enumerate(tokens):
            prefixes.setdefault(tuple(tokens[:index]), set()).add(successor)
    return {prefix: sorted(successors) for prefix, successors in prefixes.items()}


def predict_request(model, tokenizer, request, adapter, constrain=False):
    rendered = tokenizer.apply_chat_template(request_messages(request), tokenize=False, add_generation_prompt=True)
    prefixes = grammar_prefixes(tokenizer) if constrain else None
    if adapter is None:
        arm = "base"
        output, = generate_prompts(model, tokenizer, [rendered], prefix_tokens=prefixes)
    else:
        rank, layers, _ = inspect_adapter(adapter)
        arm = f"rank_{rank}"
        with lora(model, rank, layers) as parameters:
            restore_adapter(adapter, parameters)
            output, = generate_prompts(model, tokenizer, [rendered], prefix_tokens=prefixes)
    operators = parse(output)
    return {"arm": arm, "request": request, "constrained": constrain, "output": output,
            "valid_program": operators is not None, "operators": operators}
