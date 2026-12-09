"""Stream and mix trusted HF corpora (Science/Edu, Math, Code, Indonesian) into .npy memmap shards."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DomainSource:
    """One streaming Hugging Face text source and its target token share."""

    name: str
    dataset_id: str
    subset: Optional[str]
    split: str
    text_column: str
    weight: float


DEFAULT_MIDTRAIN_SOURCES: Tuple[DomainSource, ...] = (
    DomainSource("science_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 0.35),
    DomainSource("math", "HuggingFaceTB/finemath", "finemath-4plus", "train", "text", 0.25),
    DomainSource("coding", "codeparrot/codeparrot-clean", None, "train", "content", 0.20),
    DomainSource("indonesian_web", "HuggingFaceFW/fineweb-2", "ind_Latn", "train", "text", 0.15),
    DomainSource("indonesian_wiki", "wikimedia/wikipedia", "20231101.id", "train", "text", 0.05),
)


def _iter_hf_texts(source: DomainSource) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(source.dataset_id, source.subset, split=source.split, streaming=True)
    for row in ds:
        text = row.get(source.text_column)
        if isinstance(text, str) and text.strip():
            yield text


def build_midtrain_memmap(
    output_dir: Path,
    total_tokens: int,
    val_tokens: int,
    shard_tokens: int = 100_000_000,
    sources: Sequence[DomainSource] = DEFAULT_MIDTRAIN_SOURCES,
    tokenizer_name: str = "gpt2",
    seed: int = 42,
    stream_factory: Optional[Callable[[DomainSource], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Mix streaming domain texts by token budget and write flat int32 .npy shards + val.npy."""
    if total_tokens <= val_tokens:
        raise ValueError("total_tokens must be greater than val_tokens")
    if shard_tokens <= 0:
        raise ValueError("shard_tokens must be positive")
    weight_sum = sum(s.weight for s in sources)
    if not sources or weight_sum <= 0:
        raise ValueError("sources must be non-empty with positive total weight")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    eos_id = int(tok.eos_token_id)
    make_stream = stream_factory or _iter_hf_texts

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    active: List[Tuple[DomainSource, Iterator[str], float]] = [
        (s, iter(make_stream(s)), s.weight / weight_sum) for s in sources
    ]
    counts: Dict[str, int] = {s.name: 0 for s in sources}

    val_buf: List[int] = []
    shard_buf: List[int] = []
    shard_idx = 0
    written_train = 0

    def _flush_shard(tokens: List[int], path: Path) -> None:
        arr = np.asarray(tokens, dtype=np.int32)
        np.save(path, arr)

    while len(val_buf) + written_train + len(shard_buf) < total_tokens and active:
        probs = np.array([a[2] for a in active], dtype=np.float64)
        probs /= probs.sum()
        idx = int(rng.choice(len(active), p=probs))
        src, stream, _ = active[idx]
        try:
            text = next(stream)
        except StopIteration:
            active.pop(idx)
            continue

        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        ids.append(eos_id)
        counts[src.name] += len(ids)

        if len(val_buf) < val_tokens:
            need = val_tokens - len(val_buf)
            val_buf.extend(ids[:need])
            ids = ids[need:]

        if ids:
            shard_buf.extend(ids)
            while len(shard_buf) >= shard_tokens and written_train < (total_tokens - val_tokens):
                take = min(shard_tokens, (total_tokens - val_tokens) - written_train)
                _flush_shard(shard_buf[:take], output_dir / f"train_{shard_idx:04d}.npy")
                shard_buf = shard_buf[take:]
                written_train += take
                shard_idx += 1

    _flush_shard(val_buf[:val_tokens], output_dir / "val.npy")
    rem = min(len(shard_buf), max(0, (total_tokens - val_tokens) - written_train))
    if rem > 0:
        _flush_shard(shard_buf[:rem], output_dir / f"train_{shard_idx:04d}.npy")
        written_train += rem
        shard_idx += 1

    meta = {
        "tokenizer": tokenizer_name,
        "vocab_size": int(tok.vocab_size),
        "val_tokens": len(val_buf[:val_tokens]),
        "train_tokens": written_train,
        "num_train_shards": shard_idx,
        "domain_tokens": counts,
        "sources": [asdict(s) for s in sources],
    }
    (output_dir / "midtrain_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
