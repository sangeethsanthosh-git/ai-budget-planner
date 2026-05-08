# Project Documentation

## Project Title

AI Budget Planner & Expense Forecasting System

## Abstract

The AI Budget Planner & Expense Forecasting System is a Flask-based web application built to help users manage daily transactions, monitor spending patterns, and estimate future expenses. The system combines traditional transaction management with forecasting and insight generation. It uses a daily time-series forecasting pipeline, compares multiple machine learning models, optionally includes deep learning when TensorFlow is available, and keeps a safe fallback estimate so the application remains functional under all conditions.

The project emphasizes reliability, simple user experience, and safe error handling. Even if the dataset is missing, the database is empty, or TensorFlow is unavailable, the application continues to work without crashing.

## Problem Statement

Many users track expenses manually and do not have a simple tool that can both organize transactions and provide forward-looking spending guidance. Academic finance projects often focus heavily on technical models, which can make the product confusing for normal users. This project solves that by offering a clean dashboard with practical insights instead of technical model output.

## Objectives

- build a simple and practical budgeting application
- allow users to manage their financial transactions securely
- estimate a next-day planning budget from past spending data
- generate human-readable spending insights
- support deterministic local AI insights with a safe fallback mechanism
- ensure the application remains stable in low-resource or failure conditions

## Scope

The project supports:

- user authentication
- expense and income transaction management
- dashboard summaries
- monthly expense trend visualization
- next-day budget estimation using daily time-series modeling
- spending insight generation
- safe CSV import at startup

The project does not include:

- bank account integration
- online payment integration
- multi-user admin control panel
- advanced budgeting goals or notifications

## Technology Stack

- Backend: Flask, Python
- Database: SQLite
- Data Processing: Pandas, NumPy
- Machine Learning: Scikit-learn
- Deep Learning: TensorFlow (optional)
- Frontend: HTML, CSS, Jinja2, Chart.js

## Current UI Design

The interface follows a clean fintech-style dashboard layout:

- fixed sidebar navigation
- greeting header
- compact financial summary cards
- single monthly trend chart
- AI insights card
- recent transactions table

The dashboard and forecast pages remain user-focused, while the analysis page exposes model names, metrics, and comparison charts for academic review.

## Functional Modules

### 1. Authentication Module

Users can:

- create an account
- log in using username and password
- log out safely

Flask sessions are used to manage authenticated access.

### 2. Transaction Management Module

Users can:

- add transactions
- edit transactions
- delete transactions
- view transaction history

Each transaction stores:

- date
- category
- amount
- payment mode

### 3. Dashboard Module

The dashboard displays:

- total expense
- this month spending
- estimated next-day planning budget
- savings or balance overview
- monthly trend chart
- recent transactions
- spending insights

### 4. Budget Estimation Module

The budget estimation system converts expense records into a daily supervised time-series dataset and then evaluates:

- Linear Regression
- Ridge Regression
- Random Forest Regressor
- LSTM model when TensorFlow is available

If model training is not available, the app uses a fallback estimate based on recent daily averages.

### 5. AI Insights Module

The AI insights feature uses a fully local deterministic system:

- correlation analysis on the engineered daily feature set
- category-wise spending analysis
- threshold and volatility checks
- estimate-aware recommendations based on ML/DL output

This keeps the output intelligent, stable, and offline-ready.

## Non-Functional Requirements

- the app should never crash during normal use
- the app should work with or without sample data
- the app should function without TensorFlow
- the app should degrade gracefully when data is limited
- the user interface should remain simple and understandable
- internal debug and technical details should not be exposed in the frontend

## Dataset Handling

The sample dataset is stored at:

- `data/data1.csv`

Expected format:

```csv
date,category,amount
```

Processing behavior:

- date values are parsed safely
- amount values are converted to numeric form
- categories are normalized to allowed values
- invalid rows are removed safely
- malformed files do not stop application startup

If the database is empty and the dataset is valid, sample data is imported into the sample account.

## Database Design

The project uses SQLite with two main tables.

### Table: `users`

- `id`
- `username`
- `password_hash`
- `created_at`

### Table: `expenses`

- `id`
- `user_id`
- `date`
- `category`
- `amount`
- `payment_mode`
- `created_at`
- `updated_at`

Relationship:

- one user can have many transactions

## Budget Estimation Logic

### Input Preparation

- records are sorted by date
- expense records are aggregated into daily totals
- daily supervised rows are generated for budget estimation

### Daily Feature Engineering

The current forecasting pipeline uses:

- `lag_1`
- `lag_2`
- `lag_3`
- `lag_6`
- `lag_12`
- `rolling_mean_3`
- `trend`

Rows with missing lag values are dropped before training.

### ML and DL Conditions

- if there are too few daily rows after feature engineering, ML and DL models are skipped
- if TensorFlow is not installed, the LSTM model is skipped
- if any model fails, the app does not crash

### Train Test Split

- 80% of the daily supervised dataset is used for training
- 20% is used for testing
- no shuffling is applied, so the split remains time-aware

### Fallback Estimate

If model-based estimation is not available, the system estimates a next-day planning amount from the recent daily trend. This value is not a guaranteed prediction of future spending; it is a planning estimate based on historical expense behavior. If even this cannot be done, the application shows a safe not-enough-data message.

### Model Efficiency Comparison

The current cleaned sample account contains approximately 1,664 expense rows, and the analysis pipeline evaluates all four models on the same daily dataset.

The analysis page reports the following regression metrics for each model:

- MAE
- RMSE
- MAPE
- NRMSE
- R2
- Training Time

The best model is selected primarily by lowest NRMSE, with R2 used as a secondary indicator when needed. Because the system uses an honest time-based split and simple daily features, observed performance may vary across datasets and should be interpreted as a practical forecasting comparison rather than a guaranteed benchmark.

## AI Insights Logic

### Local Insight Inputs

The local AI bot uses:

- total monthly expense
- previous month expense
- highest spending category
- estimated next-day planning budget
- statistical thresholds
- correlation and volatility measures

### Local Insight Types

- top spending category observation
- spending increase or decrease from the previous month
- overspending warning
- simple saving suggestion

### Output Rules

- 2 to 4 short insights
- one sentence each
- human-readable
- no technical language
- no internal failure messages shown to the user
- no internet dependency

## Validation Rules

The application validates user input before saving:

- no empty fields
- no negative or zero amount
- no future dates
- category must be from the predefined list
- payment mode must be valid

Friendly validation messages are shown in the UI.

## Error Handling and Safety Design

This project follows a defensive design approach:

- database access is wrapped safely
- CSV import errors are handled safely
- model calls use protected execution paths
- TensorFlow import is optional
- local insight generation continues even with small datasets
- Flask has safe fallback error pages
- the user-facing dashboard and forecast pages do not show raw system/debug messages

## Major Source Files

- `app.py` : Flask routes, request flow, dashboard and forecast rendering
- `db.py` : database initialization, sample data bootstrap, CRUD operations
- `utils.py` : validation, formatting, dataset cleanup, summaries
- `model_analysis_service.py` : daily forecasting pipeline, model comparison, charts, and forecast output
- `fallback.py` : backup forecast calculation
- `data_ai_bot.py` : local deterministic AI insight generation
- `config.py` : local environment variable loading

## Route Summary

- `/` : welcome page
- `/login` : login page
- `/signup` : signup page
- `/logout` : logout action
- `/dashboard` : main dashboard
- `/expenses` : transaction list
- `/expenses/add` : add transaction
- `/expenses/edit/<expense_id>` : edit transaction
- `/expenses/delete/<expense_id>` : delete transaction
- `/forecast` : forecast and insights page
- `/analysis` : model comparison and analysis page

## Sample Account

When sample data is imported successfully:

- username: `neha`
- password: `demo123`

This is intended only for testing and demonstration.

## Testing Scenarios

The system has been designed to operate safely in the following cases:

- dataset present
- dataset missing
- dataset corrupted
- empty database
- TensorFlow unavailable
- internet unavailable
- limited daily history
- no user-created transactions

## Benefits of the Project

- easy to understand for normal users
- suitable for academic demonstration
- stable under failure conditions
- practical use of forecasting and local AI insights
- clean and modern dashboard interface

## Limitations

- forecasting quality depends on available historical data and how regular the spending pattern is
- very small datasets reduce reliability
- local AI insights are limited by available historical data
- smaller datasets reduce insight depth
- SQLite is suitable for small to medium project usage, not large enterprise scale

## Future Scope

- export reports to PDF or Excel
- add daily or monthly budget targets
- send alerts for overspending
- add category-wise budgeting goals
- support profile settings and password reset
- support multi-language UI

## Conclusion

The AI Budget Planner & Expense Forecasting System is a practical and stable financial tracking application that blends transaction management, daily forecasting, and local AI insight generation in a user-friendly way. Its strongest feature is reliability: even if advanced models are limited by data, the user still receives a functioning product with meaningful results, and the analysis page presents a transparent comparison across Linear Regression, Ridge Regression, Random Forest, and LSTM.

## References

1. Pallets Projects. Flask Documentation. Available at: https://flask.palletsprojects.com/

2. Pallets Projects. Jinja Documentation. Available at: https://jinja.palletsprojects.com/

3. Pallets Projects. Werkzeug Security Utilities Documentation. Available at: https://werkzeug.palletsprojects.com/en/stable/utils/

4. Python Software Foundation. sqlite3 - DB-API 2.0 interface for SQLite databases. Available at: https://docs.python.org/3/library/sqlite3.html

5. SQLite Consortium. SQLite Documentation. Available at: https://www.sqlite.org/docs.html

6. pandas Development Team. pandas Documentation. Available at: https://pandas.pydata.org/docs/

7. NumPy Developers. NumPy Documentation. Available at: https://numpy.org/doc/stable/

8. scikit-learn Developers. scikit-learn User Guide. Available at: https://scikit-learn.org/stable/user_guide.html

9. TensorFlow. tf.keras.layers.LSTM API Documentation. Available at: https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM

10. TensorFlow. Keras Recurrent Neural Networks Guide. Available at: https://www.tensorflow.org/guide/keras/rnn

11. Matplotlib Development Team. Matplotlib Documentation. Available at: https://matplotlib.org/stable/

12. Chart.js Contributors. Chart.js Documentation. Available at: https://www.chartjs.org/docs/latest/

13. python-dateutil Contributors. python-dateutil Documentation. Available at: https://dateutil.readthedocs.io/
