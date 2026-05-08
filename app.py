from __future__ import annotations

import csv
import logging
import os
from datetime import date
from functools import wraps
from io import StringIO
from typing import Any

from flask import Flask, flash, g, make_response, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from config import load_env_file
from data_ai_bot import generate_ai_insights
import db
from model_analysis_service import BudgetModelService
from utils import ALLOWED_CATEGORIES, PAYMENT_MODES, build_budget_snapshot, format_currency, summarize_transactions, validate_transaction_form


BASE_DIR = os.path.abspath(os.path.dirname(__file__))

load_env_file()


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "budget-planner-safe-secret")

    model_service = BudgetModelService(BASE_DIR)
    app.extensions["model_service"] = model_service

    bootstrap_messages = db.bootstrap_database()
    bootstrap_messages.extend(model_service.startup_messages)

    app.config["BOOTSTRAP_MESSAGES"] = bootstrap_messages
    app.config["DEMO_AVAILABLE"] = db.get_user_by_username(db.SAMPLE_USERNAME) is not None
    app.config["DL_AVAILABLE"] = model_service.tensorflow_available
    app.config["ML_AVAILABLE"] = model_service.sklearn_available
    app.logger.setLevel(logging.INFO)
    for message in bootstrap_messages:
        app.logger.info("[startup] %s", message)

    @app.template_filter("currency")
    def currency_filter(value: Any) -> str:
        return format_currency(value)

    @app.before_request
    def load_current_user() -> None:
        g.current_user = None
        user_id = session.get("user_id")
        if user_id is not None:
            user = db.get_user_by_id(int(user_id))
            if user:
                g.current_user = user
            else:
                session.clear()

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "current_user": g.get("current_user"),
            "allowed_categories": ALLOWED_CATEGORIES,
            "payment_modes": PAYMENT_MODES,
            "demo_available": app.config.get("DEMO_AVAILABLE", False),
            "dl_available": app.config.get("DL_AVAILABLE", False),
            "ml_available": app.config.get("ML_AVAILABLE", False),
        }

    def login_required(view):
        @wraps(view)
        def wrapped_view(*args, **kwargs):
            if g.get("current_user") is None:
                flash("Please log in to continue.", "warning")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped_view

    def build_user_context(include_analysis_charts: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[str]]:
        records = db.get_expenses_for_user(g.current_user["id"])
        summary = summarize_transactions(records)
        settings = db.get_user_settings(g.current_user["id"])
        summary["budget_snapshot"] = build_budget_snapshot(summary, settings.get("monthly_budget"))
        analysis = model_service.get_user_analysis(
            g.current_user["id"],
            records,
            include_charts=include_analysis_charts,
            render_mode="buffer",
        )
        ai_insights = generate_ai_insights(summary, analysis)
        return records, summary, analysis, ai_insights

    @app.route("/")
    def index():
        if g.get("current_user"):
            return redirect(url_for("dashboard"))
        return render_template("welcome.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.get("current_user"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            if not username or not password:
                flash("Username and password are required.", "error")
                return render_template("login.html")

            user = db.get_user_by_username(username)
            if not user or not check_password_hash(user["password_hash"], password):
                flash("Invalid username or password.", "error")
                return render_template("login.html")

            session["user_id"] = user["id"]
            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if g.get("current_user"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            if not username or not password or not confirm_password:
                flash("All fields are required.", "error")
                return render_template("signup.html")

            if len(username) < 3:
                flash("Username must be at least 3 characters long.", "error")
                return render_template("signup.html")

            if len(password) < 4:
                flash("Password must be at least 4 characters long.", "error")
                return render_template("signup.html")

            if password != confirm_password:
                flash("Passwords do not match.", "error")
                return render_template("signup.html")

            success, message = db.create_user(username, generate_password_hash(password))
            flash(message, "success" if success else "error")
            if success:
                return redirect(url_for("login"))

        return render_template("signup.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        _records, user_summary, analysis, ai_insights = build_user_context()
        return render_template(
            "dashboard.html",
            user_summary=user_summary,
            dashboard_forecast=analysis["forecast_result"],
            ai_insights=ai_insights,
            quick_form_values={
                "date": date.today().isoformat(),
                "category": "Food",
                "amount": "",
                "payment_mode": "Cash",
            },
        )

    @app.route("/dashboard/quick-add", methods=["POST"])
    @login_required
    def quick_add_transaction():
        cleaned_data, errors = validate_transaction_form(request.form)
        if errors:
            for error in errors:
                flash(error, "error")
            return redirect(url_for("dashboard"))

        success, message = db.create_expense(g.current_user["id"], cleaned_data)
        flash(message, "success" if success else "error")
        if success:
            model_service.invalidate_user_cache(g.current_user["id"])
        return redirect(url_for("dashboard"))

    @app.route("/budget/target", methods=["POST"])
    @login_required
    def set_budget_target():
        raw_budget = request.form.get("monthly_budget", "").strip()
        try:
            monthly_budget = round(float(raw_budget), 2)
        except ValueError:
            flash("Please enter a valid monthly budget amount.", "error")
            return redirect(request.referrer or url_for("dashboard"))

        if monthly_budget <= 0:
            flash("Monthly budget must be greater than zero.", "error")
            return redirect(request.referrer or url_for("dashboard"))

        success, message = db.set_monthly_budget(g.current_user["id"], monthly_budget)
        flash(message, "success" if success else "error")
        return redirect(request.referrer or url_for("dashboard"))

    @app.route("/expenses")
    @login_required
    def expenses():
        records = db.get_expenses_for_user(g.current_user["id"])
        user_summary = summarize_transactions(records)
        return render_template("expenses.html", records=records, user_summary=user_summary)

    @app.route("/expenses/export")
    @login_required
    def export_expenses():
        records = db.get_expenses_for_user(g.current_user["id"])
        csv_buffer = StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Date", "Category", "Amount", "Entry Type", "Payment Mode"])
        for item in records:
            writer.writerow(
                [
                    item["date"],
                    item["category"],
                    item["amount"],
                    item["entry_type"],
                    item["payment_mode"],
                ]
            )

        response = make_response(csv_buffer.getvalue())
        response.headers["Content-Type"] = "text/csv; charset=utf-8"
        response.headers["Content-Disposition"] = 'attachment; filename="transactions.csv"'
        return response

    @app.route("/expenses/add", methods=["GET", "POST"])
    @login_required
    def add_expense():
        form_values = {
            "date": "",
            "category": "Food",
            "amount": "",
            "payment_mode": "Cash",
        }

        if request.method == "POST":
            cleaned_data, errors = validate_transaction_form(request.form)
            form_values = cleaned_data
            if errors:
                for error in errors:
                    flash(error, "error")
                return render_template("expense_form.html", form_values=form_values, form_mode="add")

            success, message = db.create_expense(g.current_user["id"], cleaned_data)
            flash(message, "success" if success else "error")
            if success:
                model_service.invalidate_user_cache(g.current_user["id"])
                return redirect(url_for("expenses"))

        return render_template("expense_form.html", form_values=form_values, form_mode="add")

    @app.route("/expenses/edit/<int:expense_id>", methods=["GET", "POST"])
    @login_required
    def edit_expense(expense_id: int):
        expense = db.get_expense_by_id(expense_id, g.current_user["id"])
        if not expense:
            flash("Transaction not found.", "error")
            return redirect(url_for("expenses"))

        form_values = {
            "date": expense["date"],
            "category": expense["category"],
            "amount": expense["amount"],
            "payment_mode": expense["payment_mode"],
        }

        if request.method == "POST":
            cleaned_data, errors = validate_transaction_form(request.form)
            form_values = cleaned_data
            if errors:
                for error in errors:
                    flash(error, "error")
                return render_template("expense_form.html", form_values=form_values, form_mode="edit", expense_id=expense_id)

            success, message = db.update_expense(expense_id, g.current_user["id"], cleaned_data)
            flash(message, "success" if success else "error")
            if success:
                model_service.invalidate_user_cache(g.current_user["id"])
                return redirect(url_for("expenses"))

        return render_template("expense_form.html", form_values=form_values, form_mode="edit", expense_id=expense_id)

    @app.route("/expenses/delete/<int:expense_id>", methods=["POST"])
    @login_required
    def delete_expense(expense_id: int):
        success, message = db.delete_expense(expense_id, g.current_user["id"])
        flash(message, "success" if success else "error")
        if success:
            model_service.invalidate_user_cache(g.current_user["id"])
        return redirect(url_for("expenses"))

    @app.route("/forecast")
    @login_required
    def forecast():
        _records, user_summary, analysis, ai_insights = build_user_context()
        return render_template(
            "forecast.html",
            user_summary=user_summary,
            monthly_series=user_summary["monthly_series"],
            forecast_result=analysis["forecast_result"],
            ai_insights=ai_insights,
        )

    @app.route("/analysis")
    @login_required
    def analysis():
        _records, user_summary, analysis_payload, ai_insights = build_user_context(include_analysis_charts=True)
        return render_template(
            "analysis.html",
            user_summary=user_summary,
            analysis=analysis_payload,
            ai_insights=ai_insights,
        )

    @app.errorhandler(404)
    def page_not_found(_error):
        return render_template("error.html", title="Page Not Found", message="The page you requested does not exist."), 404

    @app.errorhandler(500)
    def internal_server_error(_error):
        return (
            render_template(
                "error.html",
                title="Safe Recovery",
                message="Something unexpected happened, but the app recovered safely. Please continue using the available pages.",
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
