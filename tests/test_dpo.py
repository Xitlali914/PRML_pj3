from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

from code.data.io_utils import write_jsonl
from code.train.dpo import (
    BUCKETS,
    collate_sequences,
    load_training_buckets,
    make_preferences,
    sequence_log_probs,
    main,
)


class DpoPreferenceTests(unittest.TestCase):
    def test_train_command_does_not_require_collection_arguments(self):
        with TemporaryDirectory() as temporary_directory:
            preferences = Path(temporary_directory) / "missing.jsonl"
            with self.assertRaisesRegex(FileNotFoundError, "preference metadata"):
                main(
                    [
                        "train",
                        "--sft-adapter",
                        "adapter",
                        "--preferences",
                        str(preferences),
                        "--output-dir",
                        "output",
                    ]
                )

    def test_training_bucket_loader_rejects_non_train_records(self):
        with TemporaryDirectory() as temporary_directory:
            instances_dir = Path(temporary_directory)
            sorting_rows = [
                {
                    "fold": "train",
                    "seed": size,
                    "difficulty": {"size": size},
                }
                for game, size in BUCKETS
                if game == "sorting"
            ]
            mapreader_rows = [
                {
                    "fold": "train",
                    "seed": distance,
                    "difficulty": {"distance": distance},
                }
                for game, distance in BUCKETS
                if game == "mapreader"
            ]
            write_jsonl(instances_dir / "sorting_train.jsonl", sorting_rows)
            write_jsonl(instances_dir / "mapreader_train.jsonl", mapreader_rows)
            write_jsonl(
                instances_dir / "test.jsonl",
                [{"fold": "test", "difficulty": {"size": 3}}],
            )

            buckets = load_training_buckets(instances_dir)

            self.assertEqual(set(buckets), set(BUCKETS))
            self.assertTrue(all(len(rows) == 1 for rows in buckets.values()))

            sorting_rows[0]["fold"] = "test"
            write_jsonl(instances_dir / "sorting_train.jsonl", sorting_rows)
            with self.assertRaisesRegex(ValueError, "non-training instance"):
                load_training_buckets(instances_dir)

    def test_pairs_only_candidates_with_the_same_context(self):
        instance = {"game": "sorting", "seed": 7}
        better = SimpleNamespace(
            reward=SimpleNamespace(total=1.0),
            success=True,
            turns=[
                SimpleNamespace(input_ids=[10, 11, 20], action_len=1, old_logp=[-0.2])
            ],
        )
        worse = SimpleNamespace(
            reward=SimpleNamespace(total=-0.5),
            success=False,
            turns=[
                SimpleNamespace(input_ids=[10, 11, 21], action_len=1, old_logp=[-0.7])
            ],
        )
        different_context = SimpleNamespace(
            reward=SimpleNamespace(total=-1.0),
            success=False,
            turns=[
                SimpleNamespace(input_ids=[10, 12, 22], action_len=1, old_logp=[-1.0])
            ],
        )

        pairs = make_preferences(instance, [better, worse, different_context])

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["fold"], "train")
        self.assertEqual(pairs[0]["prompt_ids"], [10, 11])
        self.assertEqual(pairs[0]["chosen_ids"], [20])
        self.assertEqual(pairs[0]["rejected_ids"], [21])
        self.assertEqual(pairs[0]["chosen_ref_logp"], -0.2)
        self.assertEqual(pairs[0]["rejected_ref_logp"], -0.7)

    def test_collation_masks_prompt_and_left_padding(self):
        sequences = [([1, 2], [3, 4]), ([5], [6])]
        batch, completion_mask = collate_sequences(
            sequences, pad_token_id=0, device="cpu"
        )

        self.assertTrue(
            torch.equal(
                batch["input_ids"],
                torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]]),
            )
        )
        self.assertTrue(
            torch.equal(
                batch["attention_mask"],
                torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]]),
            )
        )
        self.assertTrue(
            torch.equal(completion_mask, torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
        )

    def test_sequence_log_probs_score_completion_tokens_only(self):
        class NextTokenModel:
            def __call__(self, input_ids, attention_mask, logits_to_keep):
                batch_size, sequence_length = input_ids.shape
                logits = torch.zeros(batch_size, sequence_length, 8)
                next_tokens = input_ids[:, 1:]
                logits[:, :-1].scatter_(
                    2, next_tokens.unsqueeze(-1), 2.0
                )
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])

        log_probs = sequence_log_probs(
            NextTokenModel(),
            [([1, 2], [3, 4]), ([5], [6])],
            pad_token_id=0,
            device="cpu",
        )
        token_log_prob = torch.log_softmax(torch.tensor([2.0] + [0.0] * 7), dim=0)[0]

        self.assertTrue(
            torch.allclose(log_probs, torch.tensor([2.0, 1.0]) * token_log_prob)
        )


if __name__ == "__main__":
    unittest.main()
