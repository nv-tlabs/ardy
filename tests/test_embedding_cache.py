# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib

import numpy as np

from scripts.interactive_demo.embedding_cache import EmbeddingCache


def test_empty_namespace_preserves_prompt_only_key(tmp_path):
    cache = EmbeddingCache(cache_dir=str(tmp_path))

    assert cache._make_key("walk forward") == hashlib.sha256(b"walk forward").hexdigest()


def test_namespace_invalidates_same_prompt(tmp_path):
    first = EmbeddingCache(cache_dir=str(tmp_path), namespace="encoder=a@1;adapter=b@2;preprocess=3")
    second = EmbeddingCache(cache_dir=str(tmp_path), namespace="encoder=a@4;adapter=b@2;preprocess=3")

    assert first._make_key("walk forward") != second._make_key("walk forward")


def test_namespaces_do_not_share_disk_entries(tmp_path):
    first = EmbeddingCache(cache_dir=str(tmp_path), namespace="encoder@1")
    second = EmbeddingCache(cache_dir=str(tmp_path), namespace="encoder@2")
    value = np.ones((1, 4), dtype=np.float32)

    first._disk_save(first._make_key("jab"), value)

    assert first.contains("jab")
    assert not second.contains("jab")
