# AI Budget Planner

A Flask-based personal finance app for tracking transactions, reviewing spending trends, generating local AI-style insights, and forecasting upcoming expenses.

## Screenshots

### Dashboard
![Dashboard](docs/screenshots/dashboard.png)

### Forecast
![Forecast](docs/screenshots/forecast.png)

### Transactions
![Transactions](docs/screenshots/expenses.png)

## Features

- User signup and login with Flask sessions
- Add, edit, delete, and review transactions
- Dashboard with quick transaction entry
- Monthly budget target tracking with progress feedback
- Forecast page with spending trend chart
- Local insight generation without external APIs
- CSV export for transaction history
- Safe fallback behavior when data or ML dependencies are limited

## Tech Stack

- Python
- Flask
- SQLite
- Pandas
- NumPy
- Scikit-learn
- TensorFlow (optional)
- Chart.js

## Project Structure

```text
.
|-- app.py
|-- db.py
|-- utils.py
|-- model_analysis_service.py
|-- data_ai_bot.py
|-- templates/
|-- static/
|-- data/
|-- diagram/
`-- docs/screenshots/
```

## Run Locally

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a local env file:

```bash
copy .env.example .env
```

4. Start the app:

```bash
python app.py
```

5. Open `http://127.0.0.1:5000`

## Demo Login

- Username: `neha`
- Password: `demo123`

## Notes

- The app can bootstrap sample data from `data/data1.csv`.
- TensorFlow is optional. The app falls back gracefully when deep learning support is unavailable.
- Insights are generated locally from stored transactions and model output.
