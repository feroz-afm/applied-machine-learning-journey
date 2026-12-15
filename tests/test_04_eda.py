def test_eda_summary(load):
    m = load("04-exploratory-data-analysis/eda_summary.py")
    df = m.iris_frame()
    info = m.overview(df)
    assert info["rows"] == 150 and info["categorical"] == ["species"] and info["missing"] == 0
    top = m.strongest_correlations(df, 1)[0]
    assert {top[0], top[1]} == {"petal length (cm)", "petal width (cm)"} and top[2] > 0.95
    balance = m.class_balance(df["species"])
    assert balance == {"setosa": 0.333, "versicolor": 0.333, "virginica": 0.333}


def test_eda_plots(load, tmp_path):
    summary = load("04-exploratory-data-analysis/eda_summary.py")
    plots = load("04-exploratory-data-analysis/eda_plots.py")
    df = summary.iris_frame()
    files = [plots.histograms(df, tmp_path), plots.correlation_heatmap(df, tmp_path),
             plots.boxplot_by_group(df, "petal length (cm)", "species", tmp_path)]
    assert all(f.exists() and f.stat().st_size > 1000 for f in files)
