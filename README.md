# Diabetes Prediction

This project predicts a diabetes diagnosis from lifestyle and clinical measurements. Logistic Regression and Random Forest are compared, and a Streamlit app returns the probability.

## Dataset

Kaggle diabetes prediction data (not included).

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.664 | 0.695 |
| Random Forest | 0.667 | 0.700 |

Note: both models reach a similar score, which suggests that these measurements carry limited signal for the diagnosis.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/Predicting-Diabetes
