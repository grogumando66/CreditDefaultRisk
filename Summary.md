
Hybrid Regression-Classification Model for Credit Default Risk





Brief Summary :

We developed a machine learning framework to predict credit default risk,
focusing on the probability of loan default and expected loss, using dataset of
‘All Lending Club loan data’. We handled data preprocessing, feature
engineering, and applied classification and regression models, including
Logistic Regression,Random Forest, Support Vector Machines, and Multi-
Layer Perceptron. We cleaned the dataset to address missing values,
categorical variables, and potential data leakage. To tackle class imbalance,
we used SMOTE. We evaluated the models with metrics like Accuracy, F1-
Score, AUC for classification, and RMSE, R2 for regression. Our Logistic
Regression model performed robustly, achieving an AUC of 0.796 and
capturing 92.7% of the actual portfolio loss. This framework offers a scalable
solution for financial institutions to assess credit risk effectively.



Model Development

=> Phase 1: Classification
Logistic Regression -
Random Forest Classifier – interpretable and powerful.
Logistic Regression – as a linear baseline model.
MLP  – performance benchmarking.
SMOTE – used to balance class distribution.

=> Phase 2: Regression
Random Forest Regressor – ensemble model for RUL estimation.
XGBoost Regressor – boosted trees for more accurate cycle forecasting.


Classification Matrices saved to ---- cls_metrics_val.json

All the loss predicted for who will default is saved to expected_loss_test.csv

