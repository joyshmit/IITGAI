# IITGAI
Recruitment Task for iitgai
Power Grid Demand Forecasting (Predictive Paradox)
Overview
This repository contains my submission for the Predictive Paradox recruitment task. The goal of this project is to predict the short-term megawatt (MW) demand on the national electricity grid.
I built a classical machine learning pipeline using advanced feature engineering and an XGBoost Regressor optimized for real-world time-series data.
________________________________________ 
Task 1 & 2: Data Cleaning and EDA
Time-series data must be perfectly continuous, so handling anomalies carefully was my first priority.
•	Missing Values: I found a few missing hours in the dataset. Instead of dropping these rows which would break the timeline or filling them with zeros, I used Linear Interpolation. Since power grid demand is a continuous physical state, taking the midpoint between the known prior hour and the next hour is the most realistic fix.
•	Outliers & Anomalies: Grid data often has large 1-hour spikes due to sensor errors or sudden load-shedding. I used the Interquartile Range (IQR) method to detect these extreme statistical outliers. I mathematically clipped them to the upper and lower bounds so the XGBoost model wouldn't misled by sensor glitches.
•	EDA Visualizations: I generated a 6-plot suite ,included in the notebook to show the data has predictable micro-seasonality and macro-seasonality (summer vs. winter peaks).
________________________________________
Task 3: Feature Engineering Strategy
Because ARIMA and Prophet were not allowed, I had to manually teach the XGBoost model how to understand time and remember the past.
1. Simulating Grid Memory (Lags)
To predict the future, the model needs to know the recent past. I created:
•	load_1hr_ago: Captures immediate short-term momentum.
•	load_yesterday: The grid state exactly 24 hours ago.
•	load_last_week: A 168-hour lag. This is crucial for weekend predictions (e.g., predicting a Sunday afternoon requires knowing what happened last Sunday afternoon, not last Monday).
2. Cyclic Time Encoding
Standard algorithms treat "Hour 23" (11 PM) and "Hour 0" (Midnight) as being 23 steps apart. In reality, they are right next to each other. To fix this, I converted the hour data through Sine and Cosine transformations. This wraps the 24-hour timeline into a mathematical circle, helping the tree model easily learn the overnight transitions.
3. Merging the Macro-Economic Data
The World Bank dataset was given in a "Wide Format" (years as horizontal columns). ML models can't read data structured like this. I used pandas melt() to unpivot the data into a vertical Long Format. I then extracted the Year from the hourly grid data and merged the GDP and Population growth metrics, using a forward fill to help the model understand the long-term economic baseline for each specific year.
________________________________________
Task 4: Model Training & Preventing Overfitting
Time-series models often overfit,memorizing the past but failing on future data. To ensure this model works on real-world unseen data, I implemented strict safeguards:
1.	Strict Sequential Split: No random shuffling (random_state=42 on train/test split causes data leakage in time-series). I split the data chronologically: 75% Train, 10% Validation, 15% Test.
2.	Early Stopping: I set up a 3-way split. The model trains on the 75%, but checks its math against the 10% Validation set every single round. If its validation score does not improve for 50 rounds, it immediately aborts training to prevent memorizing the noise.
3.	Regularization: I applied L1 (Lasso) and L2 (Ridge) penalties inside the XGBoost parameters, and restricted the trees to be shallow (max_depth=5).
________________________________________
Results & Feature Importance 
(Note: The exact MAE/MAPE are printed at the bottom of the Jupyter Notebook!)
•	Test MAE: 399.97 MW
•	Test MAPE: 3.87%
•	Generalization Gap: The Training MAPE and Testing MAPE were nearly identical, mathematically proving that the model is not overfitting and is ready for live deployment.
What drives the grid? (Feature Insights)
Looking at the XGBoost feature importance plot:
1.	The 24-Hour Lag: load_yesterday is the strongest predictor. Human behavior operates on a strict 24-hour loop.
2.	Cyclic Time: The hour_sin and hour_cos features were big drivers, proving that the daily rising and setting of the sun dictates AC/Lighting usage.
3.	Macro Economics: The GDP and Population stats didn't dictate the hourly spikes, but they created a the baseline "ceiling" that increases overall demand year over year.

