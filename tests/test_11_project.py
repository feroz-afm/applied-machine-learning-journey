def test_project_end_to_end(load, tmp_path):
    train = load("11-projects/breast-cancer-diagnosis/train.py")
    predict = load("11-projects/breast-cancer-diagnosis/predict.py")
    report = train.run(out_dir=tmp_path)
    assert report["test_roc_auc"] > 0.97
    assert report["test_recall_malignant"] >= 0.9
    assert 0.05 <= report["threshold"] <= 0.9
    bundle = predict.load_model(tmp_path / "model.joblib")
    X, y, _ = train.load_data()
    out = predict.predict(bundle, X[:20])
    assert len(out) == 20 and {o["label"] for o in out} <= {"benign", "malignant"}
    assert (tmp_path / "report.json").exists()
