# AI Budget Planner & Expense Forecasting System

A Flask-based personal finance web application for tracking transactions, viewing spending trends, generating local AI insights, and estimating next month expenses. The app is designed to stay stable even when the dataset is missing, the database is empty, or TensorFlow is unavailable.

## Overview

This project combines:

- transaction management with authentication
- a modern dashboard for financial tracking
- next-month expense forecasting using ML, optional DL, and fallback logic
- local AI-powered spending insights based on dataset statistics and model output
- safe deterministic fallback insights when data is limited

The user interface is intentionally simple and practical. It focuses on:

- summary cards
- predicted next month expense
- spending insights
- monthly expense trend
- recent transactions

## Key Features

- User signup and login using Flask sessions
- Add, edit, delete, and view transactions
- Dashboard with total expense, monthly spending, forecast, and balance overview
- Monthly budget target tracking with progress status
- Monthly expense trend chart
- AI Insights section with short, human-readable suggestions
- CSV export for transaction history
- Forecasting using:
  - Linear Regression
  - Random Forest Regressor
  - optional LSTM when TensorFlow is available
  - fallback average logic when models cannot run
- Local AI insights using:
  - correlation analysis
  - category spending analysis
  - statistical thresholds
  - ML/DL forecast output
- Safe startup and safe recovery behavior
- Offline-friendly frontend with local Chart.js support

## Tech Stack

- Python 3.10 / 3.11
- Flask
- SQLite
- Pandas
- NumPy
- Scikit-learn
- TensorFlow (optional)
- Chart.js

## Project Structure

```text
project/
  app.py
  config.py
  db.py
  utils.py
  ml_model.py
  dl_model.py
  fallback.py
  data_ai_bot.py
  requirements.txt
  README.md
  PROJECT_DOCUMENTATION.md
  budget_planner.db
  .env
  data/
    data1.csv
    dataset1.csv
  templates/
    base.html
    welcome.html
    login.html
    signup.html
    dashboard.html
    expenses.html
    expense_form.html
    forecast.html
    error.html
  static/
    css/
      style.css
    js/
      chart.umd.min.js
```

## Setup

1. Install Python 3.10 or 3.11.
2. Open a terminal in the project folder.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
python app.py
```

5. Open the browser:

```text
http://127.0.0.1:5000
```

## Environment Variables

The project supports local configuration through a `.env` file.

Example:

```env
FLASK_SECRET_KEY=change-this-secret
```

Notes:

- The app works fully offline.
- No API keys are required for insights.
- The AI insights are generated from local spending data and model output.

## Dataset Information

Primary sample dataset:

- `data/data1.csv`

Expected format:

```csv
date,category,amount
```

Dataset handling rules:

- If the database is empty and `data/data1.csv` exists, valid rows are imported.
- If the file is missing, the app starts with an empty database.
- If the file is corrupted or formatted incorrectly, invalid rows are ignored safely.
- Dates are converted to datetime.
- Amount values are converted to numeric.
- Categories are normalized and cleaned.
- Invalid rows are dropped without crashing the app.

## Sample Login

If sample data is imported successfully, a sample account is created:

- Username: `neha`
- Password: `demo123`

This sample information is kept out of the UI and only documented here for testing.

## Forecasting Workflow

1. Expense records are sorted by date.
2. Monthly expense totals are created from transaction history.
3. If there are at least 3 months of data:
   - Linear Regression is attempted
   - Random Forest is attempted
   - LSTM is attempted only when TensorFlow is available
4. If model execution is unavailable or insufficient:
   - fallback logic estimates the next month from recent spending
5. If even fallback cannot run:
   - the app safely reports that there is not enough data

The UI only shows the final forecasted value and does not expose technical model details.

## AI Insights Workflow

The AI Insights feature uses a fully local deterministic flow:

1. Monthly expense history is converted into structured series data.
2. Category totals, trend direction, and statistical thresholds are calculated.
3. Forecast output from the trained ML/DL pipeline is included when available.
4. The bot returns a short list of local insights without internet access.

Insight types include:

- highest spending category
- month-to-month change
- overspending detection
- simple savings suggestion

The user always sees:

- 2 to 4 short insights
- natural, non-technical sentences
- no API error text
- no internet dependency

## Core Pages

- `/` : welcome page
- `/login` : user login
- `/signup` : user registration
- `/dashboard` : main financial dashboard
- `/expenses` : transaction history
- `/expenses/add` : add transaction
- `/expenses/edit/<id>` : edit transaction
- `/expenses/delete/<id>` : delete transaction
- `/forecast` : next month expense forecast and insights
- `/budget/target` : save or update monthly budget target
- `/expenses/export` : download transactions as CSV

## Stability and Safety

The app is designed to avoid crashes through safe fallbacks:

- database setup falls back safely if file access fails
- dataset import failures do not stop the app
- empty database is supported
- TensorFlow is optional
- local AI insight generation works without external services
- ML and DL logic are wrapped in safe execution paths
- a friendly error page is shown for unexpected failures

## Testing Checklist

The project is intended to work under these conditions:

- with sample dataset present
- without sample dataset
- with empty database
- without TensorFlow
- without internet access
- without API keys
- without user input data

## Limitations

- Forecast accuracy depends on the amount and quality of spending data.
- Small datasets reduce forecasting quality.
- Deep learning needs more historical data than ML models.
- Very small datasets reduce the variety and confidence of local AI insights.

## Disclaimer

This system provides estimates and budgeting support only. It is not financial advice.

## Additional Documentation

For full project documentation, architecture notes, module descriptions, and evaluation-ready details, see:

- [PROJECT_DOCUMENTATION.md](/c:/Budget/PROJECT_DOCUMENTATION.md)
