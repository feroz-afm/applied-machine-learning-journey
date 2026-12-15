# Applied Machine Learning Journey

[![CI](https://github.com/feroz-afm/applied-machine-learning-journey/actions/workflows/ci.yml/badge.svg)](https://github.com/feroz-afm/applied-machine-learning-journey/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

My structured path through machine learning, following the topics of
[CampusX](https://www.youtube.com/@campusx-official)'s *100 Days of Machine Learning* series.
Every section has notes, runnable code, and tests. Where an algorithm is written from scratch, a
test checks it against scikit-learn, so the maths is verified and not only written down.

## Sections

| # | Section | Inside |
| --- | --- | --- |
| 01 | [Python for Data Science](01-python-for-data-science) | Days 1-10: NumPy, pandas, plotting |
| 02 | [Statistics](02-statistics) | descriptive stats, CLT, confidence intervals, z and permutation tests |
| 03 | [Data Preprocessing](03-data-preprocessing) | imputation, outliers, `ColumnTransformer` |
| 04 | [Exploratory Data Analysis](04-exploratory-data-analysis) | summaries and standard EDA plots |
| 05 | [Feature Engineering](05-feature-engineering) | transforms, binning, polynomial, selection |
| 06 | [Supervised Learning](06-supervised-learning) | linear/logistic regression and k-NN from scratch, model comparison |
| 07 | [Unsupervised Learning](07-unsupervised-learning) | k-means and PCA from scratch, DBSCAN |
| 08 | [Model Evaluation](08-model-evaluation) | metrics from scratch, CV, accuracy paradox |
| 09 | [Hyperparameter Tuning](09-hyperparameter-tuning) | grid vs random search |
| 10 | [Deep Learning](10-deep-learning) | perceptron, NumPy MLP with backprop |
| 11 | [Projects](11-projects) | end-to-end breast cancer diagnosis |
| | [Notes](Notes) | glossary, interview questions |

## Highlights

- **Scratch vs library:** linear regression, logistic regression, k-NN, k-means, PCA, metrics and
  a two-layer neural network are written in NumPy and tested against scikit-learn.
- **No leakage:** every preprocessing step is fitted on training data only, inside pipelines.
- **Honest results:** the k-means and XOR examples show real local minima instead of hiding them.
- **End-to-end project:** test ROC-AUC 0.986 and malignant recall 0.952 on a held-out split.

## Run it

```bash
git clone https://github.com/feroz-afm/applied-machine-learning-journey.git
cd applied-machine-learning-journey
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python 06-supervised-learning/linear_regression_scratch.py
pytest -q
```

## Tests

`pytest` runs **25 tests** in about ten seconds; GitHub Actions runs them and `ruff` on every
push.

## Roadmap

- [x] Python, statistics, preprocessing, EDA, feature engineering
- [x] Supervised and unsupervised learning, evaluation, tuning
- [x] Neural network basics in NumPy
- [ ] PyTorch: CNNs for images, training on GPU
- [ ] More projects: regression on housing prices, NLP text classification

## Author

**Md Feroz Ahmed** — CSE student, Pundra University of Science & Technology, Bogura

[Portfolio](https://feroz-portfolio-h82y.vercel.app/) ·
[LinkedIn](https://www.linkedin.com/in/md-feroz-ahmed-8126b53aa/) ·
[Kaggle](https://www.kaggle.com/mdferozahmedafm) ·
[GitHub](https://github.com/feroz-afm)

Released under the [MIT License](LICENSE).
