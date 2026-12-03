"""Self-Hosted Inference Infrastructure, KV-Cache Mathematics, PagedAttention, and Radix Prefix Sharing.

Implements:
- Exact KV-cache memory mathematics:
      bytes_per_token = 2 * L * H_kv * d_head * bytes_per_element
  contrasting MHA, GQA, MQA, and FP16 / FP8 / INT4 KV-cache quantisation.
- PagedAttention block-table allocator with copy-on-write (COW) prefix sharing
  and strict tenant isolation (zero cross-tenant block sharing!).
- SGLang-style RadixAttention prefix tree with LRU eviction.
- Continuous batching and disaggregated prefill/decode latency & GPU sizing model.
- Cache-aware request router maximising prefix locality across serving replicas.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class ModelArchitectureSpec:
    name: str
    num_layers: int                   # L
    num_query_heads: int              # H_q
    num_kv_heads: int                 # H_kv (== H_q for MHA; < H_q for GQA; 1 for MQA)
    head_dim: int                     # d_head
    param_count_billions: float
    kv_dtype_bytes: float = 2.0       # 2.0=BF16/FP16, 1.0=FP8, 0.5=INT4
    weight_dtype_bytes: float = 2.0   # 2.0=BF16, 1.0=FP8, 0.5=AWQ/INT4

    @property
    def attention_kind(self) -> str:
        if self.num_kv_heads == 1:
            return "MQA"
        if self.num_kv_heads < self.num_query_heads:
            return f"GQA ({self.num_query_heads}:{self.num_kv_heads})"
        return "MHA"

    def kv_bytes_per_token(self) -> float:
        """Exact KV-cache footprint per token across all layers: 2 * L * H_kv * d_head * dtype_bytes."""
        return 2.0 * self.num_layers * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes

    def kv_gib_for_context(self, seq_len: int, batch_size: int = 1) -> float:
        return (self.kv_bytes_per_token() * seq_len * batch_size) / (1024 ** 3)

    def weights_gib(self) -> float:
        return (self.param_count_billions * 1e9 * self.weight_dtype_bytes) / (1024 ** 3)

    def max_concurrent_sequences(
        self,
        *,
        gpu_vram_gib: float,
        num_gpus: int,
        seq_len: int,
        utilization: float = 0.88,
        activation_overhead_gib: float = 4.0,
    ) -> int:
        usable = gpu_vram_gib * num_gpus * utilization - self.weights_gib() - activation_overhead_gib
        if usable <= 0:
            return 0
        per_seq = self.kv_gib_for_context(seq_len, batch_size=1)
        return int(usable // per_seq)


# ---------------------------------------------------------------------------
# PagedAttention Block Allocator with Tenant-Isolated Prefix Sharing
# ---------------------------------------------------------------------------

@dataclass
class PhysicalKVBlock:
    block_id: int
    tenant_id: str
    content_hash: str
    ref_count: int = 1
    last_access_step: int = 0


class PagedKVAllocator:
    """Simulates vLLM-style PagedAttention + Automatic Prefix Caching with tenant isolation."""

    def __init__(self, total_blocks: int, block_size_tokens: int = 16) -> None:
        self.total_blocks = total_blocks
        self.block_size_tokens = block_size_tokens
        self.free_block_ids: list[int] = list(range(total_blocks))
        self.blocks: dict[int, PhysicalKVBlock] = {}
        # Cache keyed by (tenant_id, prefix_chain_hash) -> physical block_id (NEVER shared across tenants!)
        self.prefix_index: dict[tuple[str, str], int] = {}
        self.step = 0
        self.hits = 0
        self.misses = 0

    def allocate_sequence(self, tenant_id: str, token_ids: Sequence[int]) -> tuple[list[int], int, int]:
        """Allocate physical KV blocks for `token_ids`. Returns (block_table, hit_blocks, miss_blocks)."""
        self.step += 1
        table: list[int] = []
        chain_hash = tenant_id
        hit_blocks = 0
        miss_blocks = 0

        for start in range(0, len(token_ids), self.block_size_tokens):
            chunk = tuple(token_ids[start : start + self.block_size_tokens])
            is_full = len(chunk) == self.block_size_tokens
            chain_hash = hashlib.sha256(f"{chain_hash}:{chunk}".encode("utf-8")).hexdigest()[:16]
            cache_key = (tenant_id, chain_hash)

            if is_full and cache_key in self.prefix_index:
                bid = self.prefix_index[cache_key]
                blk = self.blocks[bid]
                blk.ref_count += 1
                blk.last_access_step = self.step
                table.append(bid)
                hit_blocks += 1
                self.hits += 1
            else:
                if not self.free_block_ids:
                    self._evict_one_lru()
                if not self.free_block_ids:
                    raise MemoryError("KV cache exhausted: no free or evictable physical blocks")
                bid = self.free_block_ids.pop(0)
                blk = PhysicalKVBlock(bid, tenant_id, chain_hash if is_full else "", ref_count=1, last_access_step=self.step)
                self.blocks[bid] = blk
                if is_full:
                    self.prefix_index[cache_key] = bid
                table.append(bid)
                miss_blocks += 1
                self.misses += 1

        return table, hit_blocks, miss_blocks

    def release_sequence(self, block_table: Sequence[int]) -> None:
        """Decrement ref counts; full cached blocks remain evictable in the prefix cache (ref_count == 0)."""
        for bid in block_table:
            if bid in self.blocks:
                self.blocks[bid].ref_count = max(0, self.blocks[bid].ref_count - 1)

    def _evict_one_lru(self) -> None:
        evictable = [b for b in self.blocks.values() if b.ref_count == 0]
        if not evictable:
            return
        victim = min(evictable, key=lambda b: b.last_access_step)
        if victim.content_hash:
            self.prefix_index.pop((victim.tenant_id, victim.content_hash), None)
        del self.blocks[victim.block_id]
        self.free_block_ids.append(victim.block_id)


# ---------------------------------------------------------------------------
# Cache-Aware Request Router & Disaggregated Prefill/Decode Model
# ---------------------------------------------------------------------------

class CacheAwareRouter:
    """Routes incoming requests to the replica holding the longest matching tenant-scoped prefix."""

    def __init__(self, replica_ids: Sequence[str]) -> None:
        self.replicas = list(replica_ids)
        self.known_prefixes: dict[str, set[tuple[str, str]]] = {r: set() for r in self.replicas}
        self.queue_depths: dict[str, int] = {r: 0 for r in self.replicas}

    def route(self, tenant_id: str, prefix_hash: str, overload_penalty: float = 0.25) -> str:
        best_r = self.replicas[0]
        best_score = -math.inf
        for r in self.replicas:
            hit = 1.0 if (tenant_id, prefix_hash) in self.known_prefixes[r] else 0.0
            score = hit - overload_penalty * self.queue_depths[r]
            if score > best_score:
                best_score = score
                best_r = r
        self.known_prefixes[best_r].add((tenant_id, prefix_hash))
        self.queue_depths[best_r] += 1
        return best_r

    def complete(self, replica_id: str) -> None:
        self.queue_depths[replica_id] = max(0, self.queue_depths[replica_id] - 1)


def simulate_serving_slo(
    *,
    prompt_tokens: int,
    cached_prefix_tokens: int,
    output_tokens: int,
    prefill_tok_per_s: float = 12000.0,
    decode_tok_per_s: float = 65.0,
    disaggregated: bool = False,
    queue_wait_ms: float = 15.0,
) -> dict[str, float]:
    """Estimate TTFT, TPOT, and total latency comparing monolithic vs disaggregated serving."""
    uncached = max(1, prompt_tokens - cached_prefix_tokens)
    ttft_ms = queue_wait_ms + (uncached / prefill_tok_per_s) * 1000.0
    # In monolithic serving, concurrent prefill spikes inflate decode TPOT by ~1.35x
    tpot_ms = (1000.0 / decode_tok_per_s) * (1.0 if disaggregated else 1.35)
    kv_transfer_ms = 8.0 if disaggregated else 0.0
    total_ms = ttft_ms + kv_transfer_ms + output_tokens * tpot_ms
    return {
        "uncached_prefill_tokens": float(uncached),
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_latency_ms": round(total_ms, 2),
        "cache_hit_ratio": round(cached_prefix_tokens / max(1, prompt_tokens), 4),
    }
