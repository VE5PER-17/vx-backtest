"""别名数据源（sources.yaml 的 cost_as）：成本按指向的币查，且不被当成周期。"""
from vx import config as cfg


def test_alias_costs_equal_target():
    for alias, target in (("BTC21", "BTC"), ("ETH21", "ETH")):
        assert cfg.cost_symbol(alias) == target
        for prof in ("default", "legacy_validation"):
            assert cfg.cost_for(alias, prof) == cfg.cost_for(target, prof)


def test_non_alias_unchanged():
    assert cfg.cost_symbol("SOL") == "SOL"
    assert cfg.cost_symbol("BTC-USDT-SWAP") == "BTC"
    assert cfg.cost_for("SOL")["slip"] == cfg.cost_for("ADA")["slip"]
    assert cfg.cost_for("BTC")["slip"] < cfg.cost_for("SOL")["slip"]


def test_alias_registered_tfs_has_no_meta_keys():
    assert cfg.registered_tfs("ETH21") == ["1m"]
    assert "cost_as" not in cfg.registered_tfs("BTC21")
