# Data Preprocessing

Models learn only from numbers in a clean table. Preprocessing gets the data there **without
leaking information from the test set**.

| Step | Typical tools |
| --- | --- |
| Missing values | `SimpleImputer(strategy="median")`, `KNNImputer`, missing indicator |
| Categorical data | `OneHotEncoder` (nominal), `OrdinalEncoder` (ordered) |
| Scaling | `StandardScaler` (z-score), `MinMaxScaler` (0-1), `RobustScaler` (outliers) |
| Outliers | IQR rule, capping (winsorising), log transform |
| Combining | `ColumnTransformer` + `Pipeline` |

**Golden rule:** split first, then `fit` every transformer on the training data only.
A `Pipeline` inside cross-validation does this automatically.
