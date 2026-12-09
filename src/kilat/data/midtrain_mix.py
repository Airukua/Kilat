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
    DomainSource("science_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 0.30),
    DomainSource("math", "HuggingFaceTB/finemath", "finemath-4plus", "train", "text", 0.22),
    DomainSource("coding", "codeparrot/codeparrot-clean", None, "train", "content", 0.18),
    DomainSource("indonesian_web", "HuggingFaceFW/fineweb-2", "ind_Latn", "train", "text", 0.22),
    DomainSource("indonesian_wiki", "wikimedia/wikipedia", "20231101.id", "train", "text", 0.08),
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


def extend_gpt2_tokenizer(
    output_dir: Path,
    target_vocab_size: int = 58496,
    sample_docs_per_source: int = 25000,
    base_tokenizer: str = "gpt2",
    sources: Sequence[DomainSource] = (DEFAULT_MIDTRAIN_SOURCES[3], DEFAULT_MIDTRAIN_SOURCES[4], DEFAULT_MIDTRAIN_SOURCES[2]),
    stream_factory: Optional[Callable[[DomainSource], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Extend GPT-2 with top frequent tokens from Indonesian/Code corpora (preserves all 50257 base IDs)."""
    from itertools import islice
    from transformers import AutoTokenizer

    base_tok = AutoTokenizer.from_pretrained(base_tokenizer, use_fast=True)
    base_len = len(base_tok)
    if target_vocab_size <= base_len:
        raise ValueError(f"target_vocab_size ({target_vocab_size}) must exceed base vocab ({base_len})")
    need = target_vocab_size - base_len
    make_stream = stream_factory or _iter_hf_texts

    corpus = [t for src in sources for t in islice(make_stream(src), sample_docs_per_source)]
    donor = base_tok.train_new_from_iterator(iter(corpus), vocab_size=target_vocab_size)
    existing = set(base_tok.get_vocab().keys())
    candidates = [tok for tok, _ in sorted(donor.get_vocab().items(), key=lambda kv: kv[1]) if tok not in existing]
    new_tokens = candidates[:need]

    subword_map: Dict[str, List[int]] = {}
    for tok_str in new_tokens:
        raw_text = donor.convert_tokens_to_string([tok_str])
        sub_ids = base_tok.encode(raw_text, add_special_tokens=False)
        subword_map[str(base_len + len(subword_map))] = sub_ids or [int(base_tok.eos_token_id)]

    base_tok.add_tokens(new_tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_tok.save_pretrained(str(output_dir))
    (output_dir / "added_tokens_subwords.json").write_text(json.dumps(subword_map), encoding="utf-8")
    return {"base_vocab_size": base_len, "added_tokens": len(new_tokens), "new_vocab_size": len(base_tok)}
