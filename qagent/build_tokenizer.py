"""Build & verify a 100%-lossless Byte-Level BPE Tokenizer (vocab=8192) for QuatSO4-QuantumAgent-25M,
and pre-tokenize WikiText-103 into uint16 memory-mapped binary shards for blazing-fast GPU training.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-25M"
WT_DIR = Path(os.environ.get("WIKITEXT103_DIR", r"d:\manhua\data_wikitext103_full"))

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|thought|>",
    "<|/thought|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    "<|verified|>",
]


def corpus_iterator(wt_train_path: Path, max_wt_bytes: int = 45_000_000) -> Iterator[str]:
    # 1. Sample of real WikiText-103 English prose (45 MB -> rich English vocabulary)
    if wt_train_path.exists():
        with open(wt_train_path, "rb") as f:
            chunk_sz = 1_000_000
            read_so_far = 0
            while read_so_far < max_wt_bytes:
                raw = f.read(chunk_sz)
                if not raw:
                    break
                read_so_far += len(raw)
                yield raw.decode("utf-8", errors="ignore")

    # 2. Local scientific, mathematical, code & Chinese technical corpus (from quat-qft-sim)
    for rel in [
        "README.md",
        "formal/QAgentVerify.lean",
        "formal/QuatPhysics.lean",
        "report/phase2_report.tex",
        "report/phase3_report.tex",
        "qagent/operators.py",
        "qagent/models.py",
        "qagent/quantum_advantage.py",
        "qagent/evo_engine.py",
    ]:
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            # Repeat scientific/Chinese domain slightly so quantum & Chinese subwords get clean merges
            for _ in range(4):
                yield txt


def build_and_save_tokenizer(vocab_size: int = 8192) -> PreTrainedTokenizerFast:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    t0 = time.perf_counter()
    tok.train_from_iterator(corpus_iterator(WT_DIR / "wt103_train.u8"), trainer=trainer)
    print(f"[Tokenizer] Trained Byte-Level BPE vocab={tok.get_vocab_size()} in {time.perf_counter()-t0:.2f}s")

    tok_json = OUT_DIR / "tokenizer.json"
    tok.save(str(tok_json))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=SPECIAL_TOKENS[2:],
        clean_up_tokenization_spaces=False,
    )
    hf_tok.save_pretrained(str(OUT_DIR))

    # Strict lossless round-trip verification (English + Chinese + Greek + Math + Tool-call XML/JSON!)
    tests = [
        "The [[5,1,3]] quantum error-correcting code suppresses coherent error by 16,523x.",
        "四元数矩阵量子场论与强人工智能耦合引擎 (Quat-SO4 2026) αβγ ⊗ SO(4) ≅ (S³×S³)/ℤ₂!",
        '<|user|>Simulate 4-qubit GHZ.<|assistant|><|tool_call|>{"tool":"qsv_simulate","n":4}<|/tool_call|><|verified|>',
    ]
    for s in tests:
        ids = hf_tok.encode(s, add_special_tokens=False)
        rt = hf_tok.decode(ids, skip_special_tokens=False)
        assert rt == s, f"Round-trip mismatch:\n  orig: {s!r}\n  rt:   {rt!r}"
    print(f"[Tokenizer] Lossless round-trip verified across EN/ZH/Math/Tool-Call! Saved to {OUT_DIR}")
    return hf_tok


def pretokenize_wikitext(hf_tok: PreTrainedTokenizerFast) -> dict:
    assert hf_tok.vocab_size <= 65535
    stats = {}
    raw_tok = hf_tok._tokenizer
    for split, fname in [("train", "wt103_train.u8"), ("valid", "wt103_valid.u8"), ("test", "wt103_test.u8")]:
        src = WT_DIR / fname
        dst = WT_DIR / f"wt103_bpe8k_{split}.u16"
        if not src.exists():
            print(f"[Pretok] {src} not found, skipping.")
            continue
        t0 = time.perf_counter()
        raw_bytes = src.read_bytes()
        # Process in 4 MB chunks along newline boundaries for clean BPE boundaries and low peak RAM
        chunks = []
        pos = 0
        n_bytes = len(raw_bytes)
        step = 4_000_000
        while pos < n_bytes:
            end = min(n_bytes, pos + step)
            if end < n_bytes:
                nl = raw_bytes.rfind(b"\n", pos, end)
                if nl > pos:
                    end = nl + 1
            chunks.append(raw_bytes[pos:end].decode("utf-8", errors="ignore"))
            pos = end

        all_ids = []
        # Fast Rust batch encoding
        batch_sz = 16
        for i in range(0, len(chunks), batch_sz):
            encs = raw_tok.encode_batch(chunks[i : i + batch_sz])
            for e in encs:
                all_ids.append(np.asarray(e.ids, dtype=np.uint16))
        arr = np.concatenate(all_ids) if all_ids else np.zeros(0, dtype=np.uint16)
        arr.tofile(dst)
        dt = time.perf_counter() - t0
        bpt = n_bytes / max(len(arr), 1)
        stats[split] = {"bytes": n_bytes, "tokens": int(len(arr)), "bytes_per_token": bpt, "path": str(dst)}
        print(f"[Pretok] {split:5s}: {n_bytes:>11,d} B -> {len(arr):>11,d} tok ({bpt:.3f} B/tok) in {dt:.2f}s -> {dst.name}")
    return stats


if __name__ == "__main__":
    tok = build_and_save_tokenizer(8192)
    st = pretokenize_wikitext(tok)
    meta_path = WT_DIR / "wt103_bpe8k_stats.json"
    if WT_DIR.exists():
        meta_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
