from pathlib import Path

from hy3_fa_powercap.config import load_config
from hy3_fa_powercap.workload import stage_shapes
from hy3_fa_powercap.analysis.mac_model import attention_cost


CONFIG = Path("configs/hy3_tp4_chunk16k.yaml")


def test_config_and_stage_shapes():
    cfg = load_config(CONFIG)
    shapes = stage_shapes(cfg.workload)
    assert len(shapes) == 5
    assert [s.kv_length for s in shapes] == [16384, 32768, 49152, 65536, 81920]
    assert all(s.query_heads == 16 and s.kv_heads == 2 and s.head_dim == 128 for s in shapes)


def test_attention_cost_stage_1_and_5():
    cfg = load_config(CONFIG)
    s1, *_, s5 = stage_shapes(cfg.workload)
    c1 = attention_cost(s1)
    expected_pairs_s1 = 16384 * (16384 + 1) // 2
    assert c1.valid_pairs == expected_pairs_s1
    assert c1.attention_macs == 2 * 1 * 16 * 128 * expected_pairs_s1
    c5 = attention_cost(s5)
    expected_pairs_s5 = 16384 * (4 * 16384) + expected_pairs_s1
    assert c5.valid_pairs == expected_pairs_s5
    assert c5.attention_flops == 2 * c5.attention_macs
