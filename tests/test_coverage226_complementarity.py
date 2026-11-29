from operational.coverage226.complementarity import breakdown


def test_complementarity_breakdown_partitions_reference_universe() -> None:
    universe = {"a", "b", "c", "d", "e"}
    result = breakdown(universe, {"a", "b"}, {"b", "c"})
    assert result == {"event_only": 1, "rgb_only": 1, "both": 1, "neither": 2}
    assert sum(result.values()) == len(universe)
