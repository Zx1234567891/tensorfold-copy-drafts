"""Exercise the patched TensorFold decoder with deterministic CPU logits."""
from __future__ import annotations

import argparse
import ast
import random
import sys
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def extract(tree, class_name, method_name=None):
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    if method_name is None:
        return cls
    return next(node for node in cls.body if getattr(node, "name", None) == method_name)


def load_decoder(checkout):
    base = checkout / "src/tensorfold"
    multi = base / "families/deepseek_v41/cuda/multi.py"
    tree = ast.parse(multi.read_text(encoding="utf-8"))
    components = [
        extract(tree, "CopyDrafts"),
        extract(tree, "MultiDecoder", "_round"),
        extract(ast.parse((base / "cuda/streams.py").read_text(encoding="utf-8")), "Stream"),
    ]
    env = dict(time=time, dataclass=dataclass, field=field, _ht=lambda *_: None,
               ROUND_STATS=False, EAGER_ABSORB=False, HOST_TRACE=False,
               CONF_LOG=False, DEPTH_POLICY="fixed")
    for component in components:
        source = "from __future__ import annotations\n" + ast.unparse(component)
        exec(compile(source, str(multi), "exec"), env)
    return env["CopyDrafts"], env["Stream"], env["_round"]


class HostBuffers(SimpleNamespace):
    def __getitem__(self, key):
        return np.zeros(8, dtype=np.int64)


class CopyTests(unittest.TestCase):
    def test_pick_longest_then_most_recent(self):
        prompt = list(range(20)) + [55] + list(range(2, 20)) + [99] * 30
        lookup = CopyDrafts(prompt)
        self.assertEqual(lookup.suggest(list(range(20)), 100, 16)[0], 55)
        self.assertEqual(lookup.suggest(list(range(12, 20)), 100, 16)[0], 99)
        self.assertEqual(lookup.suggest([0] * 100 + list(range(13, 20)), 100, 16), [])

    def test_cap_and_remaining_room(self):
        lookup = CopyDrafts(list(range(50)))
        tail = list(range(10))
        self.assertEqual(lookup.suggest(tail, 100, 16), list(range(10, 17)))
        lookup.record(7, 6)
        self.assertEqual(len(lookup.suggest(tail, 100, 32)), 15)
        self.assertEqual(len(lookup.suggest(tail, 6, 16)), 5)
        self.assertEqual(len(lookup.suggest(tail, 100, 6)), 5)
        self.assertEqual(lookup.suggest(tail, 4, 16), [])
        self.assertEqual(lookup.suggest(list(range(49)), 100, 16), [])

    def test_large_token_ids(self):
        prompt = list(range(125000, 125200)) * 70
        lookup = CopyDrafts(prompt)
        self.assertEqual(lookup.suggest(prompt[:22], 100, 16), prompt[22:29])
        self.assertEqual(lookup.suggest(list(range(22)), 100, 16), [])

    def run_oracle(self, seeded, limit=150, eos=()):
        # Feed position-keyed tokens through the real _round and Stream.take.
        # Negative proposals stand in for DSpark during ordinary drafting rounds.
        prompt = list(range(200))
        truth = prompt.copy()
        if seeded:
            for position in (13, 44, 77, 110):
                truth[position] = random.Random(12345 + position).randint(500, 999)
        state = Stream(prompt, limit, sampling=12345 if seeded else None)
        state.copy_drafts = CopyDrafts(prompt)
        state.take(truth[:1])
        state.pending, state.base, state.size = truth[0], 0, 1024
        buffers = HostBuffers(set=lambda *_: None, view=lambda: None)
        state.st = SimpleNamespace(index=0, sc=SimpleNamespace(length=len(prompt), host=buffers))

        def sample(logits, positions, sampling):
            self.assertEqual(sampling, 12345 if seeded else None)
            self.assertEqual(len(logits), len(positions))
            return [truth[i - len(prompt)] for i in positions]

        def forward(windows):
            _, _, _, position, tokens, _ = windows[0]
            self.assertEqual(position, len(prompt) + len(state.out) - 1)
            self.assertTrue(1 <= len(tokens) <= 16)
            self.assertEqual(tokens[0], state.out[-1])
            return tokens, None

        runner = SimpleNamespace(engram_touch=lambda *_: None, forward=forward)
        decoder = SimpleNamespace(
            e=SimpleNamespace(_sample=sample), _step=lambda *_: None,
            _shape=lambda: [], _agree=lambda *_: None, max_rows=16, runner=runner,
            _drafts=lambda *_: [[-1] * 5], drafters={1: SimpleNamespace(last_conf=[[1] * 5])},
            _ends=lambda _: eos, rounds=0, round_log=[], _broken=lambda *_: None,
        )
        while not state.done:
            decode_round(decoder, [state], 5)
        self.assertGreater(state.copy_drafts.rounds, 0)
        self.assertGreater(state.copy_drafts.accepted, 0)
        if seeded:
            self.assertLess(state.copy_drafts.accepted, state.copy_drafts.proposed)
        expected = truth[:limit]
        if eos:
            expected = expected[:expected.index(eos[0]) + 1]
        self.assertEqual(state.out, expected)

    def test_greedy(self):
        self.run_oracle(False)

    def test_target_rejects_mismatch(self):
        self.run_oracle(True)

    def test_stop_inside_window(self):
        self.run_oracle(False, eos=(19,))

    def test_short_output_limit(self):
        self.run_oracle(True, limit=33)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="TensorFold checkout with patches 0001 and 0002 applied")
    args = parser.parse_args()
    CopyDrafts, Stream, decode_round = load_decoder(args.checkout.resolve())
    unittest.main(argv=[sys.argv[0]], verbosity=2)
