#!/usr/bin/env python
"""LoRA-tune Gemma on pilot transcripts from make_data.py.

mlx_lm.lora does the training. Only the dataset differs: each example is a
transcript split into segments, tokenized segment by segment exactly as
pilot.py feeds the model at run time, with the loss on the last segment
(one model reply) only.

    python gemma/train.py                    # gemma/data -> gemma/adapters/tello-v1
    python gemma/train.py --iters 400 --adapter-path gemma/adapters/tello-v2

About 25 s a step for Gemma 4 12B on an M3 Pro (36 GB): plan for hours.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P  # noqa: E402

P.offline_if_cached(P.MODEL)  # before mlx_lm imports huggingface_hub

import mlx_lm.lora as lora  # noqa: E402
import mlx_lm.tuner.datasets as datasets  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class SegmentDataset:
    """{"segments": [text, ...]}: train on the last segment only."""

    def __init__(self, data, tokenizer):
        self._data, self.tok = data, tokenizer

    def process(self, d):
        ids = [self.tok.encode(s, add_special_tokens=False) for s in d["segments"]]
        prompt = [t for seg in ids[:-1] for t in seg]
        return prompt + ids[-1], len(prompt)

    def __getitem__(self, i):
        return self._data[i]

    def __len__(self):
        return len(self._data)


def create_dataset(data, tokenizer, config):
    return SegmentDataset(data, tokenizer)


datasets.create_dataset = create_dataset  # load_dataset looks it up here

if __name__ == "__main__":
    defaults = [
        "--model", P.MODEL, "--train", "--data", os.path.join(HERE, "data"),
        "--adapter-path", os.path.join(P.ADAPTERS, "tello-v1"),
        "-c", os.path.join(HERE, "lora.yaml"),
    ]
    sys.argv = [sys.argv[0]] + defaults + sys.argv[1:]  # later flags win
    lora.main()
