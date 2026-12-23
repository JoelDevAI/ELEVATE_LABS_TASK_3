# Task 3: Linear Regression (AI & ML Internship, Elevate Labs)

In this task I used linear regression to predict house prices, first with just one feature (area) and then with all of them.

## Files
- `linear_regression.py` - the code
- `Housing.csv` - dataset (545 houses, 13 columns)
- `regression_line.png`, `actual_vs_predicted.png` - plots
- `output.txt` - printed results
- `interview_questions.md` - my answers to the interview questions

## What I did
1. Loaded the data and checked for missing values (there were none). The copy I downloaded had every row twice, so I removed the repeats and the extra id column.
2. Changed yes/no columns to 1/0 and made dummy columns for furnishing status.
3. Split the data 80/20 into train and test sets.
4. Trained a simple and a multiple linear regression model.
5. Checked both with MAE, MSE and R², and plotted the results.

## Results
| Model | MAE | MSE | R² |
|---|---|---|---|
| Simple (area only) | 14.7 lakh | 3.68 × 10¹² | 0.27 |
| Multiple (all features) | 9.7 lakh | 1.75 × 10¹² | 0.65 |

![Regression line](regression_line.png)
![Actual vs predicted](actual_vs_predicted.png)

## What I understood
- Area alone explains only about 27% of the variation in price. Adding the other features takes it to about 65%.
- In the simple model, each extra sq ft adds about 426 to the price. In the multiple model it is about 236, because other features now explain part of it.
- Holding everything else the same, one more bathroom adds about 10.9 lakh and air conditioning about 7.9 lakh.
- Unfurnished houses are about 4.1 lakh cheaper than furnished ones.
- Coefficient sizes can't be compared directly since features have different units (1 sq ft vs 1 bathroom).
- The model struggles more with very expensive houses.

## How to run
    pip install pandas matplotlib scikit-learn
    python linear_regression.py
