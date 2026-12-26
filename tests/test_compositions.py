from financial_xai.compositions import Event, discover_sequences, mine_sequences


def test_mine_sequences_distinguishes_order():
    events = [Event("A", "SHOCK", 0, 0), Event("A", "DRAWDOWN_DEPTH", 3, 7), Event("A", "SHOCK", 10, 10)]
    found = mine_sequences(events, max_gap=5, max_length=2)
    assert "SHOCK -> DRAWDOWN_DEPTH" in found
    assert "DRAWDOWN_DEPTH -> SHOCK" in found


def test_null_discovery_returns_plus_one_pvalues():
    events = [Event("A", "SHOCK", i * 4, i * 4) for i in range(5)] + [Event("A", "DRAWDOWN_DEPTH", i * 4 + 2, i * 4 + 2) for i in range(5)]
    stats = discover_sequences(events, max_gap=3, max_length=2, n_null=19, seed=7, block_size=None)
    assert stats
    assert all(0 < item.p_value <= 1 for item in stats)
