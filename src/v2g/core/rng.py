"""可复现随机数生成器工具。

同时提供：
- make_legacy_random_state: 构造 np.random.RandomState（Mersenne Twister）以匹配基准随机数序列；
- make_rng: 构造现代 np.random.Generator（PCG64），用于向量化采样；
- split_seeds: 由主种子确定性派生多个独立子种子，实现模块间随机流隔离。
"""

from __future__ import annotations

from typing import List

import numpy as np


def make_legacy_random_state(seed: int) -> np.random.RandomState:
    """构造可复现的 np.random.RandomState 实例。"""
    return np.random.RandomState(int(seed))


def make_rng(seed: int) -> np.random.Generator:
    """构造现代 PCG64 随机数生成器。"""
    return np.random.default_rng(int(seed))


def split_seeds(base_seed: int, count: int) -> List[int]:
    """从主种子确定性派生 count 个无重叠 32 位整数子种子。"""
    if count < 0:
        raise ValueError(f"count 不能为负，当前为 {count}")
    if count == 0:
        return []
    seq = np.random.SeedSequence(int(base_seed))
    children = seq.spawn(int(count))
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]
