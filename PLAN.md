# Project: Heart Disease Analysis Dashboard
**Objective:** Build a Streamlit web app to analyze the UCI Heart Disease dataset and provide a simple risk prediction tool.

## Technical Stack
- Language: Python
- Libraries: streamlit, pandas, plotly, scikit-learn, ucimlrepo

## Features
1. **Data Explorer:** Display raw data and key statistics.
2. **Visual Analytics:** Interactive charts showing correlation between Age/Cholesterol and Heart Disease.
3. **Risk Calculator:** A sidebar where users input patient metrics to see a "Risk Prediction" (Machine Learning).

## Data Logic
- Target variable: `num` (0 = No Disease, 1-4 = Disease). 
- Simplify `num` to binary (0 or 1) for the demo.
- Handle missing values (the dataset contains some '?').