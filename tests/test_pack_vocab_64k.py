from __future__ import annotations

import numpy as np
import pytest

from brainlab.data.pack import PackConfig, pack_stream


def test_uint16_pack_accepts_full_65536_token_id_space() -> None:
    cfg = PackConfig(seq_len=4, shard_tokens=8, eos_id=65535, dtype="uint16")
    packed = pack_stream([[65534, 65535, 1]], cfg)
    assert packed.dtype == np.uint16
    assert packed.max() == 65535


def test_pack_rejects_token_ids_outside_uint16_range_before_cast() -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535, dtype="uint16")
    with pytest.raises(ValueError, match="do not fit uint16"):
        pack_stream([[65536]], cfg)
