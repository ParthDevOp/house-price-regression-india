# House Price Prediction - Linear Regression

## Project Overview
Predicting house prices in Indian cities using Linear Regression model.

## Dataset
- **Source:** House_Price_India.csv
- **Rows:** 14,620 houses
- **Features:** 22 (bedrooms, bathrooms, area, location, etc.)
- **Target:** Price

## Model: Linear Regression

### Performance Metrics
- **R² Score:** 0.7514 (75.14% accuracy)
- **RMSE:** $187,162
- **MSE:** 35,029,743,919

### Interpretation
- Model explains 75% of price variation
- Average prediction error: ~$187k
- Good baseline model for regression task

## Files
- `linear_regression.py` - Model training code
- `House_Price_India.csv` - Dataset
- `actual_vs_predicted.png` - Visualization

## Next Steps
- Polynomial Regression (fit curves)
- Ridge/Lasso Regression (regularization)
- Decision Tree & Random Forest (non-linear)

## Author
Parth Shah