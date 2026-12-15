# Day 10 · Seaborn for Statistical Plots

Seaborn sits on top of Matplotlib and works directly with DataFrames.
```python
import seaborn as sns
sns.histplot(df, x="age", hue="survived", kde=True)
sns.boxplot(df, x="class", y="fare")
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
sns.pairplot(df, hue="species")
```
Use it for quick EDA; use Matplotlib when you need full control of a figure.
