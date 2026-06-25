# Lumina HealthPath - Patient Risk Classification
## Logistic Regression Capstone Project

## Company Overview
Lumina HealthPath is a 150-person Series B HealthTech startup
providing predictive diagnostic insights to 200+ partner hospitals.
This model replaces manual Excel-based clinical screening with
an automated, interpretable Logistic Regression classifier.

## Business Problem
Manual patient risk categorization is slow, expensive, and subjective.
This model automates screening of High Risk vs Stable patients using
metabolic markers from wearable devices and clinical records.

## Dataset
- Size: 50,000 anonymized patient records
- Features: age, bmi, glucose, activity, blood_pressure, cholesterol
- Target: risk_category (1=High Risk, 0=Stable)
- Missing values: handled via median imputation

## Modeling Approach
- Logistic Regression with class_weight='balanced'
- StandardScaler applied AFTER train/test split to prevent leakage
- Threshold tuned from 0.50 to 0.35 to achieve Recall >= 0.85
- solver='liblinear' for interpretability

## Model Performance
- Recall:    0.868  (target: >= 0.85)
- Precision: 0.499
- F1-Score:  0.633
- Threshold: 0.35

## Confusion Matrix Results
- True Positives:  3,463 High Risk correctly identified
- True Negatives:  2,527 Stable correctly identified
- False Positives: 3,482 Stable flagged as High Risk
- False Negatives:   528 High Risk missed
- False Negative Rate: 13.2% < 15% target 

## Clinical Coefficient Insights
| Feature | Coefficient | Clinical Meaning |
|---------|-------------|-----------------|
| glucose | +0.767 | Strongest risk driver |
| age | +0.360 | Older patients higher risk |
| blood_pressure | +0.326 | Hypertension increases risk |
| cholesterol | +0.320 | High cholesterol increases risk |
| bmi | +0.241 | Obesity increases risk |
| activity | -0.162 | More activity REDUCES risk |

## Why Recall Over Precision?
Missing a High Risk patient (False Negative) is more dangerous
than a false alarm (False Positive). A missed patient could
develop complications requiring emergency care. By lowering the
threshold to 0.35, we catch 86.8% of High Risk patients while
accepting more false alarms that clinicians can quickly review.

## Business Recommendations
1. Flag patients with glucose > 140 for priority review
2. Monitor elderly patients with high BMI closely
3. Encourage activity programs to reduce metabolic risk
4. Deploy model on AWS SageMaker for real-time inference
5. Schedule quarterly retraining as patient data grows

## Success Metrics Achieved
- Recall >= 0.85 (achieved 0.868)
- False Negative rate < 15% (achieved 13.2%)
- All coefficients documented and clinically validated
- Zero undefined outcomes from missing value handling

## Environment Setup
pip install pandas numpy matplotlib seaborn scikit-learn

## Files
- lumina_healthpath_regression.ipynb - Main analysis notebook
