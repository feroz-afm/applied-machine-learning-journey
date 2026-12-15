# Feature Engineering

Better features often help more than a better model.

| Technique | When |
| --- | --- |
| Log / Box-Cox / Yeo-Johnson | Right-skewed numbers (income, price) |
| Binning | Non-linear effect of age, or to reduce noise |
| Polynomial and interaction terms | Linear models that need curves or combinations |
| Date parts | Day of week, month, "is weekend" from timestamps |
| Ratios and domain features | BMI from weight and height, price per square foot |
| Feature selection | Remove noise: variance threshold, mutual information, model-based |

Every learned transform (bins, selected features) is fitted on training data only.
