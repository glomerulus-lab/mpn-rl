from mpn_rl.seeding import spawn_seeds


def test_spawn_seeds_is_deterministic() -> None:
    assert spawn_seeds(42, 8) == spawn_seeds(42, 8)


def test_spawn_seeds_returns_n_seeds() -> None:
    assert len(spawn_seeds(0, 5)) == 5


def test_spawn_seeds_decorrelates_consecutive_base_seeds() -> None:
    assert set(spawn_seeds(0, 16)).isdisjoint(spawn_seeds(1, 16))
