def test_grid_and_random_search(load):
    m = load("09-hyperparameter-tuning/grid_vs_random.py")
    result = m.run()
    for r in result.values():
        assert r["cv"] > 0.95 and r["test"] > 0.93 and r["fits"] == 80
