# Predicting Belief in Political Misinformation with Decision Trees

**Can political attitudes, political knowledge, and socioeconomic characteristics predict belief in politically aligned misinformation?**

This project uses decision tree classification and regression on 6,352 respondents from the ANES 2020 Time Series Study to find out. It was completed as a team project for HMI 7620 (Data Mining) at Kennesaw State University, Fall 2026.

**My role:** I built and tuned the decision tree classifier and evaluated it with the ROC curve, precision, recall, and F1-score.

---

## Data

- **Source:** [Affective Polarization and Misinformation Belief dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HEODWP) (Jenke, Harvard Dataverse), built from the ANES 2020 Time Series Study
- **Size:** 6,352 respondents, 34 variables. 13 predictors and 1 target were used.
- **Preprocessing:** Missing values had already been imputed in the source data, and all variables were scaled 0–1. `dropna()` removed 0 rows.

The dataset is not included in this repo. Download it from the link above to run the notebook.

| Category | Variables |
|---|---|
| Target | `misinf`: belief in in-party-congruent misinformation (0–1) |
| Political attitudes | `affpol` (affective polarization), `partyex` (party ID strength), `ideoex` (ideological extremity) |
| Political engagement | `polatt` (attention to politics), `polknow` (political knowledge) |
| Socioeconomic | `educ`, `income` |
| Demographics | `age`, `female`, `black`, `hispan`, `otherrace`, `urban` |

## Methods

Both models used a 75/25 train/test split (`random_state=321`) and `GridSearchCV` with 10-fold cross-validation.

**Classification tree**
- `misinf` was converted to a binary target: **High Belief** (≥ 0.50) vs. **Low Belief** (< 0.50). The split was 44.1% vs. 55.9%.
- The search covered `ccp_alpha`, `max_depth` 1–10, and `min_samples_leaf` 1–10, scored by ROC AUC.
- Best estimator: `DecisionTreeClassifier(ccp_alpha=0.00043, max_depth=9, min_samples_leaf=6)`, with a cross-validated ROC AUC of 0.622.

**Regression tree**
- The model predicted the continuous `misinf` score and was tuned on RMSE.
- Best estimator: `max_depth=5`, `min_samples_leaf=20`, `ccp_alpha=0`.

## Results

### Classification (test set, n = 1,588)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Low Belief | 0.63 | 0.68 | 0.66 | 900 |
| High Belief | 0.54 | 0.48 | 0.51 | 688 |
| **Accuracy** | | | **0.60** | 1,588 |

- **ROC AUC on the test set was 0.60**, compared with 0.50 for random guessing.
- Accuracy of 60% beats the 56.7% baseline you would get by always predicting "Low Belief."
- The tree's first split was on Black identity. Among Black respondents with lower political knowledge, 74% were high believers. Among non-Black respondents with very high political knowledge, only 29% were.

![Classification tree](classification_tree.png)

### Regression (test set)

| Metric | Result |
|---|---|
| MSE | 0.0671 |
| MAE | 0.2183 |
| Median absolute error | 0.2046 |
| MAPE | Not meaningful (the target includes zeros) |

The regression tree split first on political knowledge (≤ 0.875). The average score was 0.502 for the lower-knowledge group and 0.381 for the higher-knowledge group.

## Key findings

- **Political knowledge, affective polarization, Black identity, and income** were the most useful predictors in both trees.
- Higher political knowledge, education, and income were each associated with lower misinformation belief.
- **The predictors help, but they don't predict strongly.** The models only modestly beat chance and baseline. This matches the original regression study, which explained 12% of the variance (R² = 0.12).
- These results show association, not causation.

## Tools

Python, Jupyter Notebook, pandas, scikit-learn (`DecisionTreeClassifier`, `DecisionTreeRegressor`, `GridSearchCV`), matplotlib

## Team

Group 3, HMI 7620, Kennesaw State University. Repo maintained by Shelese Jenkins.

## References

- Jenke, L. (2024). Affective polarization and misinformation belief. *Political Behavior, 46*, 825–884. https://doi.org/10.1007/s11109-022-09851-w
- Jenke, L. (n.d.). Affective polarization and misinformation belief [Data set]. Harvard Dataverse. https://doi.org/10.7910/DVN/HEODWP
