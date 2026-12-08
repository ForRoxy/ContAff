# SPDX-License-Identifier: MIT
"""Construct the fixed ContAff scalar-head projection from its seed and domain."""
from functools import lru_cache
import hashlib
import numpy as np

MASTER_SEED = 20260719
MASTER_ROWS = 1536
OUTPUT_DIM = 512
MASTER_DOMAIN = b"contaff-unseen-semantic-task-head-input-projected512-v1"


def generate_rademacher() -> np.ndarray:
    total = MASTER_ROWS * OUTPUT_DIM
    flat = np.empty(total, dtype=np.int8)
    cursor = 0
    counter = 0
    while cursor < total:
        block = hashlib.sha256(
            MASTER_DOMAIN
            + b":"
            + str(MASTER_SEED).encode("ascii")
            + b":"
            + str(counter).encode("ascii")
        ).digest()
        counter += 1
        for byte in block:
            for bit in range(8):
                flat[cursor] = 1 if ((byte >> bit) & 1) else -1
                cursor += 1
                if cursor == total:
                    break
            if cursor == total:
                break
    return flat.reshape(MASTER_ROWS, OUTPUT_DIM)


def sign_fixed_qr(value: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(value, mode="reduced")
    diagonal = np.diag(r)
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    return q * signs.reshape(1, -1)


@lru_cache(maxsize=1)
def matrix() -> np.ndarray:
    return np.ascontiguousarray(sign_fixed_qr(generate_rademacher().astype(np.float64)), dtype=np.float32)
