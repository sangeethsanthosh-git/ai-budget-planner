from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = BASE_DIR / "outputs" / "AI_Budget_Planner_Project_Presentation.pptx"

NAVY = RGBColor(18, 35, 58)
TEAL = RGBColor(22, 140, 130)
GREEN = RGBColor(67, 160, 71)
GOLD = RGBColor(245, 176, 65)
LIGHT = RGBColor(246, 248, 250)
MUTED = RGBColor(94, 108, 132)
WHITE = RGBColor(255, 255, 255)


def add_bg(slide, color=LIGHT):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title(slide, title: str, subtitle: str | None = None):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.35), Inches(12.25), Inches(0.7))
    frame = box.text_frame
    frame.clear()
    paragraph = frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.bold = True
    paragraph.font.size = Pt(30)
    paragraph.font.color.rgb = NAVY
    if subtitle:
        sub = frame.add_paragraph()
        sub.text = subtitle
        sub.font.size = Pt(13)
        sub.font.color.rgb = MUTED


def add_footer(slide, number: int):
    line = slide.shapes.add_shape(1, Inches(0.55), Inches(7.08), Inches(12.25), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.color.rgb = TEAL
    box = slide.shapes.add_textbox(Inches(11.9), Inches(7.12), Inches(0.9), Inches(0.25))
    p = box.text_frame.paragraphs[0]
    p.text = f"{number:02d}"
    p.font.size = Pt(9)
    p.font.color.rgb = MUTED
    p.alignment = PP_ALIGN.RIGHT


def add_bullets(slide, items: list[str], x: float, y: float, w: float, h: float, size: int = 19):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = NAVY
        paragraph.space_after = Pt(8)
        paragraph._p.get_or_add_pPr().set("marL", "228600")
        paragraph._p.get_or_add_pPr().set("indent", "-171450")


def add_panel(slide, x, y, w, h, title: str, body: str, color=WHITE):
    shape = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = RGBColor(218, 225, 233)
    shape.text_frame.margin_left = Inches(0.18)
    shape.text_frame.margin_right = Inches(0.18)
    shape.text_frame.margin_top = Inches(0.14)
    shape.text_frame.clear()
    p = shape.text_frame.paragraphs[0]
    p.text = title
    p.font.bold = True
    p.font.size = Pt(16)
    p.font.color.rgb = TEAL
    b = shape.text_frame.add_paragraph()
    b.text = body
    b.font.size = Pt(13)
    b.font.color.rgb = NAVY
    b.space_before = Pt(4)


def add_image(slide, path: Path, x, y, w=None, h=None):
    if path.exists():
        if w is not None and h is not None:
            return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        if w is not None:
            return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
        if h is not None:
            return slide.shapes.add_picture(str(path), Inches(x), Inches(y), height=Inches(h))
    return None


def read_metrics():
    metrics_path = BASE_DIR / "outputs" / "improved_ml_pipeline" / "metrics.csv"
    if not metrics_path.exists():
        metrics_path = BASE_DIR / "outputs" / "model_comparison" / "comparison_table.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_summary():
    path = BASE_DIR / "outputs" / "improved_ml_pipeline" / "summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def add_metric_table(slide, metrics: list[dict[str, str]], x, y, w, h):
    columns = ["Model", "MAE", "RMSE", "MAPE (%)", "NRMSE"]
    if "MAPE (%)" not in metrics[0]:
        columns = ["Model", "MAE", "RMSE", "R2"]
    table = slide.shapes.add_table(len(metrics) + 1, len(columns), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for col_index, column in enumerate(columns):
        cell = table.cell(0, col_index)
        cell.text = column
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.text_frame.paragraphs[0].font.color.rgb = WHITE
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(11)
    for row_index, row in enumerate(metrics, start=1):
        for col_index, column in enumerate(columns):
            value = row.get(column, "")
            if column != "Model" and value:
                try:
                    value = f"{float(value):,.4g}"
                except ValueError:
                    pass
            cell = table.cell(row_index, col_index)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if row_index % 2 else RGBColor(235, 244, 243)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10)
            p.font.color.rgb = NAVY
    table.columns[0].width = Inches(2.7)
    for index in range(1, len(columns)):
        table.columns[index].width = Inches((w - 2.7) / (len(columns) - 1))


def build_deck():
    metrics = read_metrics()
    summary = read_summary()
    best_model = summary.get("best_model", "Linear Regression")
    raw_rows = summary.get("cleaning", {}).get("raw_rows", "sample")
    clean_rows = summary.get("cleaning", {}).get("rows_after_iqr_outlier_removal", "cleaned")
    monthly_points = summary.get("monthly_points", 48)
    supervised_points = summary.get("supervised_points", 45)
    features = summary.get(
        "features",
        ["lag_1", "lag_2", "lag_3", "rolling_mean_3", "trend"],
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    slide_no = 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide, NAVY)
    title = slide.shapes.add_textbox(Inches(0.75), Inches(0.65), Inches(7.4), Inches(1.55))
    p = title.text_frame.paragraphs[0]
    p.text = "AI Budget Planner"
    p.font.bold = True
    p.font.size = Pt(42)
    p.font.color.rgb = WHITE
    sub = title.text_frame.add_paragraph()
    sub.text = "Expense tracking, forecasting, and local AI insights"
    sub.font.size = Pt(20)
    sub.font.color.rgb = RGBColor(206, 230, 228)
    add_image(slide, BASE_DIR / "presentation_assets" / "hero.png", 7.3, 0.85, w=5.2)
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Problem Statement")
    add_bullets(
        slide,
        [
            "Manual expense tracking does not clearly show future spending risk.",
            "Users need a simple dashboard that combines records, trends, and predictions.",
            "Academic forecasting projects often expose too much technical detail to normal users.",
            "This project keeps the user experience practical while still supporting model analysis.",
        ],
        0.9,
        1.35,
        7.0,
        4.8,
    )
    add_image(slide, BASE_DIR / "presentation_assets" / "dashboard.png", 8.0, 1.15, w=4.7)
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Objectives")
    add_panel(slide, 0.8, 1.35, 3.75, 1.45, "Track", "Add, edit, delete, and view daily income or expense transactions.")
    add_panel(slide, 4.8, 1.35, 3.75, 1.45, "Forecast", "Estimate upcoming spending from historical expense behavior.")
    add_panel(slide, 8.8, 1.35, 3.75, 1.45, "Explain", "Generate short local insights that users can act on.")
    add_panel(slide, 2.05, 3.35, 3.75, 1.45, "Compare", "Evaluate multiple ML/DL models using shared metrics.")
    add_panel(slide, 6.95, 3.35, 3.75, 1.45, "Recover", "Use safe fallbacks when data or optional libraries are unavailable.")
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "System Overview")
    add_image(slide, BASE_DIR / "outputs" / "report_assets" / "system_architecture.png", 0.8, 1.05, w=6.0)
    add_bullets(
        slide,
        [
            "Flask handles routes, sessions, validation, and page rendering.",
            "SQLite stores users and transaction records.",
            "Pandas and NumPy clean data and build time-series features.",
            "Scikit-learn and optional TensorFlow produce forecasting results.",
            "Chart.js displays dashboard trends in the browser.",
        ],
        7.15,
        1.25,
        5.25,
        4.6,
        size=17,
    )
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Core Features")
    add_panel(slide, 0.75, 1.25, 3.65, 1.25, "Authentication", "Signup, login, logout, and protected dashboard pages.")
    add_panel(slide, 4.85, 1.25, 3.65, 1.25, "Transactions", "Create, update, delete, and review spending records.")
    add_panel(slide, 8.95, 1.25, 3.65, 1.25, "Dashboard", "Summary cards, monthly trend, forecast, and recent records.")
    add_panel(slide, 0.75, 3.25, 3.65, 1.25, "Forecast Page", "Next-period budget estimate with practical interpretation.")
    add_panel(slide, 4.85, 3.25, 3.65, 1.25, "AI Insights", "Deterministic local recommendations without external APIs.")
    add_panel(slide, 8.95, 3.25, 3.65, 1.25, "Analysis", "Model names, metrics, charts, and academic comparison output.")
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Dataset & Preprocessing")
    add_bullets(
        slide,
        [
            f"Input dataset: {raw_rows} transaction rows from local CSV data.",
            f"Cleaned dataset: {clean_rows} rows after parsing, expense filtering, and IQR outlier handling.",
            "Dates are parsed safely; amounts are converted to numeric values.",
            "Income-like categories are excluded for expense-only forecasting.",
            f"Monthly time series contains {monthly_points} points; supervised modeling uses {supervised_points} rows.",
        ],
        0.85,
        1.35,
        6.2,
        4.7,
        size=17,
    )
    add_image(slide, BASE_DIR / "outputs" / "presentation_assets" / "clear_correlation_heatmap.png", 7.35, 1.1, w=4.8)
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Forecasting Workflow")
    flow = [
        ("1. Collect", "User transactions and sample CSV records"),
        ("2. Clean", "Parse dates, normalize categories, remove invalid rows"),
        ("3. Engineer", ", ".join(features[:5]) + ("..." if len(features) > 5 else "")),
        ("4. Train", "Linear Regression, Ridge, Random Forest, optional LSTM"),
        ("5. Compare", "MAE, RMSE, MAPE, NRMSE, and timing"),
        ("6. Serve", "Best forecast plus safe fallback when needed"),
    ]
    x_positions = [0.75, 4.85, 8.95, 0.75, 4.85, 8.95]
    y_positions = [1.25, 1.25, 1.25, 3.55, 3.55, 3.55]
    for (title, body), x, y in zip(flow, x_positions, y_positions):
        add_panel(slide, x, y, 3.65, 1.4, title, body)
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Equations Used For Comparison", "The same test values are used for all models.")
    equations = [
        ("MAE", "MAE = (1/n) * sum |y_i - yhat_i|", "Average absolute prediction error."),
        ("RMSE", "RMSE = sqrt((1/n) * sum (y_i - yhat_i)^2)", "Penalizes large errors more strongly."),
        ("MAPE", "MAPE = (100/n) * sum |(y_i - yhat_i) / y_i|", "Percentage error; easier to compare across scales."),
        ("NRMSE", "NRMSE = RMSE / mean(|y_i|)", "Normalized error used for best-model selection."),
        ("R2", "R2 = 1 - SS_res / SS_tot", "Explains how much target variance the model captures."),
    ]
    y = 1.25
    for name, formula, meaning in equations:
        add_panel(slide, 0.85, y, 2.0, 0.72, name, meaning, color=RGBColor(235, 244, 243))
        box = slide.shapes.add_textbox(Inches(3.15), Inches(y + 0.08), Inches(9.1), Inches(0.55))
        p = box.text_frame.paragraphs[0]
        p.text = formula
        p.font.name = "Consolas"
        p.font.size = Pt(18)
        p.font.color.rgb = NAVY
        y += 1.0
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Model Comparison Results")
    add_metric_table(slide, metrics, 0.75, 1.25, 6.9, 2.6)
    add_image(slide, BASE_DIR / "outputs" / "chapter6_daily_models" / "model_performance_comparison_nrmse.png", 8.1, 1.0, w=4.2)
    add_panel(
        slide,
        0.95,
        4.55,
        11.45,
        1.0,
        "Best model",
        f"{best_model} has the lowest normalized error in the improved pipeline, so it is selected for the strongest practical forecast comparison.",
        color=RGBColor(235, 244, 243),
    )
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Prediction Output")
    add_image(slide, BASE_DIR / "outputs" / "improved_ml_pipeline" / "actual_vs_predicted_best_model.png", 0.85, 1.05, w=6.1)
    add_bullets(
        slide,
        [
            "Actual vs predicted charts show how closely the selected model follows spending movement.",
            "Random Forest Tuned improves all major error metrics compared with the base Random Forest.",
            "The result is used as a planning estimate, not a guaranteed financial prediction.",
        ],
        7.35,
        1.35,
        5.0,
        4.2,
        size=17,
    )
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Application Screens")
    add_image(slide, BASE_DIR / "presentation_assets" / "dashboard.png", 0.8, 1.2, w=5.3)
    add_image(slide, BASE_DIR / "presentation_assets" / "forecast.png", 7.15, 1.2, w=5.3)
    add_panel(slide, 0.8, 5.55, 5.3, 0.7, "Dashboard", "Daily workflow: summary cards, quick add, trend chart, and insights.")
    add_panel(slide, 7.15, 5.55, 5.3, 0.7, "Forecast", "Prediction-focused view with model-backed planning guidance.")
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Reliability & Safety")
    add_bullets(
        slide,
        [
            "The app starts safely even when sample data is missing or invalid.",
            "TensorFlow is optional; the system continues with ML or fallback estimation.",
            "Validation blocks empty fields, invalid categories, future dates, and non-positive amounts.",
            "Fallback logic uses recent averages when model training is not possible.",
            "User-facing pages hide raw technical errors and show friendly messages.",
        ],
        0.9,
        1.25,
        6.1,
        4.7,
        size=17,
    )
    add_image(slide, BASE_DIR / "outputs" / "report_assets" / "er_diagram.png", 7.4, 1.1, w=4.65)
    add_footer(slide, slide_no)
    slide_no += 1

    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_title(slide, "Limitations & Future Scope")
    add_panel(slide, 0.85, 1.25, 5.55, 2.0, "Current limitations", "Forecast quality depends on the amount and regularity of history. Small datasets reduce confidence, and SQLite is intended for small to medium project usage.")
    add_panel(slide, 6.95, 1.25, 5.55, 2.0, "Future improvements", "PDF or Excel export, category-wise budgets, overspending alerts, budgeting goals, profile settings, and larger deployment support.")
    add_panel(slide, 2.0, 4.15, 9.35, 1.0, "Conclusion", "The project combines a usable finance dashboard with transparent model comparison and safe fallback behavior, making it suitable for both demonstration and practical budgeting support.", color=RGBColor(235, 244, 243))
    add_footer(slide, slide_no)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(build_deck())
