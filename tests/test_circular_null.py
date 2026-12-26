from financial_xai.compositions import Event, discover_sequences


def test_circular_null_is_available():
    events = [Event("A", "SHOCK", i * 4, i * 4) for i in range(6)] + [Event("A", "DRAWDOWN_DEPTH", i * 4 + 2, i * 4 + 2) for i in range(6)]
    stats = discover_sequences(events, n_null=19, circular_shift=True, block_size=None)
    assert stats
