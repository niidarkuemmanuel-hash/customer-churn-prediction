# Customer Churn Prediction & Retention Intelligence

An end-to-end machine learning and business intelligence project
for identifying telecom customers at risk of churn and supporting
data-driven customer retention decisions.

**Developed by Emmanuel Robertson**  
Business Analytics | University of Ghana Business School

## Dashboard Preview

![Model Evaluation](outputs/model_evaluation.png)

[Live Interactive Dashboard](https://robertson-churn-intelligence.netlify.app) |
[Analysis Notebook](notebooks/Customer_Churn_Prediction.ipynb)

## Business Problem

Customer churn can reduce recurring revenue and increase customer
acquisition costs. This project uses historical telecom customer
data to identify customers at risk of leaving and prioritize
retention efforts.

## Dataset

Source: UCI Machine Learning Repository — Iranian Churn Dataset.

https://doi.org/10.24432/C5JW3Z

- 3,150 records
- 13 candidate predictors
- 9 selected model features
- 15.71% observed churn rate
- No missing values
- Group-aware training and test separation

Original dataset license: CC BY 4.0.

## Machine Learning Workflow

1. Data quality assessment
2. Exploratory data analysis
3. Feature selection
4. Stratified grouped data splitting
5. Baseline model evaluation
6. Logistic regression
7. Decision tree classification
8. Random forest classification
9. Hyperparameter optimization
10. Probability calibration
11. Operating threshold selection
12. Independent test evaluation

## Cross-Validation Model Comparison

| Model | Accuracy | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 84.25% | 0.00% | 0.0000 | 0.5000 | 0.1575 |
| Logistic regression | 80.93% | 88.70% | 0.5955 | 0.9271 | 0.7432 |
| Decision tree | 83.05% | 81.68% | 0.6091 | 0.9115 | 0.6944 |
| Random forest | 90.24% | 91.42% | 0.7471 | 0.9636 | 0.8421 |

Results above represent training cross-validation means for
the original candidate models.

## Final Independent Test Performance

The selected model is an optimized random forest with sigmoid
probability calibration and a training-selected decision threshold.

| Metric | Result |
|---|---:|
| Test records | 629 |
| Accuracy | 92.37% |
| Precision | 68.66% |
| Recall | 93.88% |
| F1-score | 0.7931 |
| F2-score | 0.8745 |
| ROC-AUC | 0.9773 |
| Average Precision | 0.8854 |
| Brier Score | 0.0467 |
| Decision threshold | 14.32% |

The model identified 92 of the 98 observed churn cases in the
independent holdout.

## Business Intelligence Dashboard

The interactive dashboard provides:

- Model performance indicators
- Confusion matrix
- ROC and precision-recall curves
- Interactive threshold exploration
- Customer risk segmentation
- Model comparison
- Retention recommendations

Threshold exploration is retrospective and does not replace
the original locked evaluation.

## Technologies

Python, Pandas, NumPy, Matplotlib, Scikit-learn, JupyterLab,
HTML, CSS, JavaScript, React and Git.

## Project Structure

    customer-churn-prediction/
    ├── data/
    ├── notebooks/
    ├── src/
    ├── outputs/
    ├── tests/
    ├── dashboard/
    ├── docs/
    ├── requirements.txt
    └── README.md

## Getting Started

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Run the automated tests:

    python -m unittest discover -s tests -v

Open the analytical notebook:

    python -m jupyter lab

Open dashboard/index.html in a modern browser to explore
the interactive dashboard. A local server may also be used:

    python -m http.server 8000

Then navigate to http://localhost:8000/dashboard/.

## Validation

The project includes 11 automated tests covering:

- Dataset dimensions and completeness
- Binary target validation
- Training and testing separation
- Group overlap prevention
- Prediction probability validation
- Evaluation metric reconciliation
- Confusion matrix verification
- Required project artifacts

## Limitations

This project uses historical data from a single telecom provider.

The model has not undergone external or prospective validation.
Identical selected predictor groups are kept together, but this
does not eliminate every possible form of data leakage.

The project demonstrates predictive performance and hypothetical
retention targeting. It does not establish actual revenue savings
or causal improvements in customer retention.

## Author

Emmanuel Robertson

Business Analytics | Machine Learning | Data Visualization |
Frontend Development

Portfolio: https://robertson-portfolio.netlify.app/

GitHub: https://github.com/niidarkuemmanuel-hash
