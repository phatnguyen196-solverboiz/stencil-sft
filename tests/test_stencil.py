import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from stencil_sft.adapter import LoRALinear, lora, prefix, restore_adapter, save_adapter
from stencil_sft.corpus import HELD_OUT, Job, assess, corpus, parse
from stencil_sft.experiment import IGNORE, compile_rows, supervised
from stencil_sft.inference import grammar_prefixes
from stencil_sft.verify import compare


class TokenList:
    def __init__(self, text):
        self.input_ids = [ord(character) for character in text]


class CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **_kwargs):
        return messages[-1]["content"] + "\n"

    def __call__(self, text, **_kwargs):
        return TokenList(text)


def tiny_model():
    config = LlamaConfig(vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    config._attn_implementation = "sdpa"
    return LlamaForCausalLM(config).eval().requires_grad_(False)


class StencilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_composition_split_disjoins_entire_stock_finish_pairs(self):
        splits = corpus()
        pairs = lambda rows: {(item.job.stock, item.job.finish) for item in rows}
        self.assertEqual({key: len(value) for key, value in splits.items()}, {"train": 108, "wording": 36, "composition": 18})
        self.assertEqual(pairs(splits["composition"]), HELD_OUT)
        self.assertFalse(pairs(splits["train"]) & HELD_OUT)
        self.assertEqual(pairs(splits["wording"]), pairs(splits["train"]))
        self.assertEqual({row.template for row in splits["wording"]}, {3})

    def test_parser_distinguishes_format_from_semantics(self):
        job = Job("paper", "matte", "gold", "damp")
        self.assertEqual(job.target, "FAN GOLD SET")
        self.assertIsNone(parse("FAN GOLD SET\nExplanation"))
        self.assertFalse(assess("LOAD GOLD SET", job)["semantic"])
        self.assertTrue(assess("  FAN\tGOLD SET\n", job)["semantic"])
        self.assertFalse(assess("  FAN\tGOLD SET\n", job)["exact"])

    def test_decoding_constraint_allows_every_program_and_eos_only_after_three_fields(self):
        words = "LOAD FAN PRESS SEAL BLUE GOLD BLACK SET CURE STAMP".split()
        vocabulary = {word: index + 2 for index, word in enumerate(words)}

        class WordTokenizer:
            eos_token_id = 1

            def __call__(self, text, **_kwargs):
                return SimpleNamespace(input_ids=[vocabulary[word] for word in text.split()])

        prefixes = grammar_prefixes(WordTokenizer())
        self.assertEqual(set(prefixes[()]), {vocabulary[word] for word in words[:4]})
        terminals = {prefix for prefix, values in prefixes.items() if values == [1]}
        self.assertEqual(len(terminals), 36)
        self.assertTrue(all(len(prefix) == 3 for prefix in terminals))
        for prefix in terminals:
            self.assertIn(prefix[-1], prefixes[prefix[:-1]])

    def test_completion_labels_shift_and_ignore_prompt_and_padding(self):
        tokenizer = CharTokenizer()
        examples = corpus()["train"][:3]
        ids, labels = supervised(examples[0], tokenizer)
        target = tokenizer(examples[0].job.target).input_ids
        self.assertEqual(labels.count(IGNORE), len(examples[0].request))
        self.assertEqual(labels[-(len(target) + 1):], target + [tokenizer.eos_token_id])
        self.assertEqual(ids[-len(target):], target)
        ids, labels = compile_rows(tokenizer, examples)
        self.assertEqual(ids.shape, labels.shape)
        self.assertTrue(torch.all(labels[ids.eq(tokenizer.pad_token_id)] == IGNORE))

    def test_zero_initialized_lora_is_exact_and_trains_the_residual(self):
        base = torch.nn.Linear(8, 3).requires_grad_(False)
        adapter = LoRALinear(base, 2)
        sample = torch.randn(5, 8)
        self.assertTrue(torch.equal(adapter(sample), base(sample)))
        torch.square(adapter(sample) - 1).mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(adapter.B.grad.abs().sum(), 0)

    def test_adapter_artifact_round_trip_and_restores_original_modules(self):
        model = tiny_model()
        original = model.model.layers[-1].self_attn.q_proj
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            with lora(model, 2, 1) as parameters:
                with torch.no_grad():
                    for name, value in parameters.items():
                        if name.endswith(".B"):
                            value.fill_(0.25)
                save_adapter(path, parameters, 2, 1, 123)
            self.assertIs(model.model.layers[-1].self_attn.q_proj, original)
            with lora(model, 2, 1) as reloaded:
                restore_adapter(path, reloaded)
                self.assertTrue(all(torch.equal(value, reloaded[name]) for name, value in parameters.items()))

    def test_cached_prefix_matches_native_causal_forward_with_right_padding(self):
        model = tiny_model()
        ids = torch.tensor([[3, 4, 5, 6, 7], [8, 9, 3, 0, 0]])
        labels = torch.tensor([[-100, -100, 6, 7, 1], [-100, 3, 1, -100, -100]])
        cache = prefix(model, ids, 2)
        compare(model, cache, ids, labels, 2)
        with lora(model, 2, 1) as parameters:
            with torch.no_grad():
                for name, value in parameters.items():
                    if name.endswith(".B"):
                        value.normal_(0.0, 0.1)
            compare(model, cache, ids, labels, 2)


if __name__ == "__main__":
    unittest.main()
