from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


BASE_DIR = Path(r"C:\Budget")
TARGET_DOC = BASE_DIR / "budget.docx"
BACKUP_DOC = BASE_DIR / "budget_backup_before_reformat_20260408.docx"
GENERATED_DOC = BASE_DIR / "budget_generated_20260408.docx"
ASSETS_DIR = BASE_DIR / "outputs" / "report_assets"
CHARTS_DIR = BASE_DIR / "outputs" / "model_comparison"
METRICS_PATH = CHARTS_DIR / "metrics.json"


def set_font(run, size=12, bold=False, italic=False, name="Times New Roman"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_paragraph(
    doc: Document,
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
    size: int = 12,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    style: str | None = None,
    space_after: int = 6,
):
    para = doc.add_paragraph()
    if style:
        para.style = style
    para.alignment = align
    para.paragraph_format.space_after = Pt(space_after)
    if text:
        run = para.add_run(text)
        set_font(run, size=size, bold=bold, italic=italic)
    return para


def add_bullet_list(doc: Document, items: list[str]):
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.space_after = Pt(3)
        run = para.add_run(item)
        set_font(run, size=12)


def add_heading(doc: Document, text: str, level: int = 1):
    para = doc.add_paragraph()
    para.style = f"Heading {level}"
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    para.paragraph_format.space_after = Pt(8)
    run = para.add_run(text)
    set_font(run, size=16 if level == 1 else 14, bold=True)
    return para


def add_page_break(doc: Document):
    doc.add_page_break()


def add_figure(doc: Document, path: Path, caption: str, *, width: float = 6.1):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.add_picture(str(path), width=Inches(width))
    caption_para = doc.add_paragraph()
    caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_para.paragraph_format.space_after = Pt(8)
    cap_run = caption_para.add_run(caption)
    set_font(cap_run, size=11, italic=True)


def set_document_defaults(doc: Document):
    section = doc.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.25)
    section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)

    for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Title", 20)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True


def add_page_number(paragraph):
    run = paragraph.add_run()
    set_font(run, size=10)
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def build_cover(doc: Document):
    add_paragraph(doc, "AI BUDGET PLANNER & EXPENSE FORECASTING SYSTEM", bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=12)
    add_paragraph(doc, "Project Report", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)
    add_paragraph(doc, "Submitted in partial fulfillment of the requirements for the award of the degree of", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    add_paragraph(doc, "Bachelor of Computer Applications", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
    add_paragraph(doc, "To", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    add_paragraph(doc, "[University Name]", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)
    add_paragraph(doc, "Guided by:", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "[Guide Name]", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "Submitted by:", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "[Student Name]", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "[Register Number]", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=18)
    add_paragraph(doc, "[College Name]", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Batch [Year-Year]", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_page_break(doc)


def build_front_matter(doc: Document):
    add_paragraph(doc, "CERTIFICATE", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=18)
    add_paragraph(doc, 'This is to certify that the project report entitled "AI Budget Planner & Expense Forecasting System" is a bonafide record of work carried out by the student(s) under our guidance and supervision. To the best of our knowledge, this report has not been submitted earlier for the award of any degree, diploma, or similar academic requirement.')
    add_paragraph(doc, "Place: ____________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "Date: _____________________", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=18)
    add_paragraph(doc, "Signature of the Student(s): ______________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "Signature of the Guide: __________________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(doc, "Head of Department: _____________________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_page_break(doc)

    add_paragraph(doc, "ACKNOWLEDGEMENT", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=18)
    add_paragraph(doc, "The completion of this project report is the result of support, encouragement, and guidance received from many sources. We express our sincere gratitude to our guide, faculty members, and institution for providing the academic environment required to complete this work successfully.")
    add_paragraph(doc, "We are thankful to everyone who contributed directly and indirectly to the development of the AI Budget Planner & Expense Forecasting System. Their valuable suggestions, technical support, and motivation helped us shape this project into a practical and meaningful financial management application.")
    add_paragraph(doc, "We also extend our heartfelt thanks to our family members and friends for their constant encouragement and support throughout the preparation of this report.")
    add_page_break(doc)

    add_paragraph(doc, "ABSTRACT", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=18)
    add_paragraph(doc, "The AI Budget Planner & Expense Forecasting System is a web-based financial management application designed to help users record daily transactions, monitor spending habits, and estimate future expenses. The system combines a Flask backend, SQLite database, responsive browser interface, and a forecasting engine that uses machine learning models with a safe fallback mechanism. The result is a practical budgeting tool that remains functional even when data is limited or optional deep learning components are unavailable.")
    add_paragraph(doc, "The application is organized into clear functional modules for authentication, transaction management, dashboard analytics, forecasting, and local AI insight generation. Historical expense data is processed into monthly series, after which Linear Regression and Random Forest models are evaluated. When prediction models cannot run reliably, the application switches to recent-spending averages to maintain continuity. This approach improves reliability and keeps the system suitable for academic demonstration and real-world personal use.")
    add_paragraph(doc, "The report documents the motivation, design, implementation, testing, and results of the system. It also includes the required data flow diagram, entity relationship diagram, model comparison results, and reserved screenshot spaces for final project documentation submission.")
    add_page_break(doc)


def build_contents(doc: Document):
    add_paragraph(doc, "CONTENTS", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=18)
    add_bullet_list(
        doc,
        [
            "Chapter 1: Introduction",
            "Chapter 2: Literature Survey",
            "Chapter 3: Existing System and Proposed System",
            "Chapter 4: System Design",
            "Chapter 5: Technical Stack",
            "Chapter 6: Implementation",
            "Chapter 7: Testing and Results",
            "Chapter 8: System Screenshots",
            "Chapter 9: Advantages, Limitations, and Future Scope",
            "Chapter 10: Conclusion",
            "References",
        ],
    )
    add_page_break(doc)


def build_list_of_figures(doc: Document):
    add_paragraph(doc, "LIST OF FIGURES", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, style="Title", space_after=18)
    add_bullet_list(
        doc,
        [
            "Figure 1: System architecture of the AI Budget Planner and Expense Forecasting System.",
            "Figure 2: Data Flow Diagram Level 0.",
            "Figure 3: Data Flow Diagram Level 1.",
            "Figure 4: Entity Relationship Diagram.",
            "Figure 5: Accuracy comparison of evaluated forecasting models.",
            "Figure 6: Actual versus predicted values for Linear Regression.",
            "Figure 7: Actual versus predicted values for Random Forest Regressor.",
            "Figure 8: Reserved space for dashboard screenshot.",
            "Figure 9: Reserved space for expenses page screenshot.",
            "Figure 10: Reserved space for forecast page screenshot.",
        ],
    )
    add_page_break(doc)


def build_chapters(doc: Document, metrics: dict):
    add_heading(doc, "CHAPTER 1: INTRODUCTION", 1)
    add_paragraph(doc, "Personal financial management has shifted from handwritten ledgers and simple spreadsheet records to digital tools that summarize transactions and generate visual spending reports. Even with this progress, many budget tracking systems remain reactive: they help users see what has already happened but offer limited support for anticipating what may happen next. Users often need a system that can not only store their transactions securely but also guide them toward informed spending decisions.")
    add_paragraph(doc, "The AI Budget Planner & Expense Forecasting System addresses this need by combining daily transaction management with forecasting and insight generation. The application is built as a Flask web system with SQLite as the backend database. It allows authenticated users to add, edit, delete, and review transactions while the dashboard summarizes total expense, balance, current trends, and predicted next-month expenditure.")
    add_paragraph(doc, "The core problem addressed by this project is the lack of a lightweight, reliable, and educational budgeting tool that remains useful even when the available dataset is small or advanced libraries are not available. The project solves this through a layered prediction strategy: machine learning models are attempted first, an optional deep learning model may be used when supported, and a safe fallback estimate based on recent averages ensures that the application continues to provide value under constrained conditions.")
    add_paragraph(doc, "The main objectives of the project are to design a secure personal finance platform, simplify transaction management, generate next-month expense forecasts, present human-readable AI insights, and maintain safe recovery paths during failure scenarios. The scope of the project includes user authentication, transaction handling, dashboard analytics, local forecast generation, and offline-friendly operation. Bank integration, payment gateways, and enterprise multi-user administration are intentionally excluded to keep the project focused and feasible.")

    add_heading(doc, "CHAPTER 2: LITERATURE SURVEY", 1)
    add_paragraph(doc, "Traditional budgeting methods such as notebooks, cashbooks, and spreadsheet templates have long been used to track monthly expenses. These methods improve awareness, but they depend heavily on manual effort and usually provide only static historical records. Because of this, users may struggle to identify recurring trends, seasonal peaks, or category-wise overspending before those patterns begin to affect savings.")
    add_paragraph(doc, "Modern mobile budgeting applications improve convenience through dashboards, automatic categorization rules, and cloud synchronization. However, many small-scale personal finance tools still depend on simple summaries and threshold alerts rather than user-specific predictive models. In academic project environments, this leaves room for applications that demonstrate how forecasting can be integrated meaningfully into a usable web product.")
    add_paragraph(doc, "Machine learning techniques such as Linear Regression and Random Forest Regressor are widely applied to forecasting problems because they can model historical patterns in numerical data. Linear Regression offers a simple baseline for trend estimation, while Random Forest can capture non-linear behavior through ensemble learning. In time-series style personal finance tasks, these methods are useful when monthly aggregates are available and when the system can be designed to fail safely if training conditions are weak.")
    add_paragraph(doc, "The present project draws from these ideas by integrating forecasting methods inside a lightweight Flask application. It also extends practical usefulness through deterministic local insight generation, where statistical thresholds, top categories, and recent trends are converted into short guidance statements for the user.")

    add_heading(doc, "CHAPTER 3: EXISTING SYSTEM AND PROPOSED SYSTEM", 1)
    add_paragraph(doc, "The existing system in many personal budgeting scenarios is based on manual tracking or basic expense-list applications. These solutions help users store transaction information, but they often lack secure account management, next-month forecasting, and concise explanations of emerging spending behavior. They also provide limited support when historical data is incomplete or when the user wants to understand category-wise expenditure at a glance.")
    add_paragraph(doc, "The proposed AI Budget Planner & Expense Forecasting System introduces a more structured approach. Secure login controls access to user data, the transaction module supports full CRUD operations, and the dashboard summarizes essential financial information in one place. The forecasting module evaluates historical expense totals using machine learning models and combines them with fallback logic to preserve reliability. The insight generation layer translates statistical signals into simple recommendations that a normal user can understand quickly.")
    add_paragraph(doc, "Compared with traditional expense records, the proposed system offers stronger usability, better continuity during model failure, and clearer financial interpretation. This makes the application suitable both as a final-year project and as a practical budgeting prototype.")
    add_heading(doc, "Key Differences", 2)
    add_bullet_list(
        doc,
        [
            "Existing systems mainly store past records, whereas the proposed system also predicts upcoming expenses.",
            "Manual tools provide limited guidance, whereas the proposed system generates readable local AI insights.",
            "Basic trackers may fail silently under bad data conditions, whereas the proposed system uses a safe fallback prediction path.",
            "Traditional systems often lack clean visualization, whereas the proposed system presents dashboard cards, trend charts, and report-ready outputs.",
        ],
    )

    add_heading(doc, "CHAPTER 4: SYSTEM DESIGN", 1)
    add_paragraph(doc, "The system follows a layered architecture consisting of a browser interface, Flask application logic, SQLite persistence, forecasting services, and a dashboard visualization layer. The design emphasizes clarity and fault tolerance. User actions flow through validated request handlers, after which data is stored in structured tables and reused by both the dashboard and the forecasting engine.")
    add_heading(doc, "4.1 System Architecture", 2)
    add_figure(doc, ASSETS_DIR / "system_architecture.png", "Figure 1: System architecture of the AI Budget Planner and Expense Forecasting System.")
    add_paragraph(doc, "The architecture diagram shows the relationship between the user, browser interface, Flask backend, database, forecasting engine, and the reporting dashboard. This arrangement keeps data flow predictable and allows each module to be tested independently.")
    add_heading(doc, "4.2 Data Flow Diagram", 2)
    add_figure(doc, ASSETS_DIR / "dfd_level_0.png", "Figure 2: Data Flow Diagram Level 0.")
    add_paragraph(doc, "At Level 0, the user interacts with the complete budget planner system, while the application exchanges read and write operations with the SQLite database. This high-level view captures the main external data movement in the project.")
    add_figure(doc, ASSETS_DIR / "dfd_level_1.png", "Figure 3: Data Flow Diagram Level 1.")
    add_paragraph(doc, "At Level 1, the system is decomposed into major internal modules: Authentication, Transaction Management, Dashboard, Forecasting, and Insights. Each module receives user requests and interacts with the database according to its responsibility.")
    add_heading(doc, "4.3 Entity Relationship Diagram", 2)
    add_figure(doc, ASSETS_DIR / "er_diagram.png", "Figure 4: Entity Relationship Diagram.")
    add_paragraph(doc, "The ER diagram contains two primary entities: users and expenses. The relationship is one-to-many, because one authenticated user can own many expense records. The users table stores account details, while the expenses table stores dated transaction information including category, amount, and payment mode.")

    add_heading(doc, "CHAPTER 5: TECHNICAL STACK", 1)
    add_paragraph(doc, "The project is implemented using Python with the Flask microframework for request handling and view rendering. SQLite is used as the relational database because it is lightweight, easy to deploy, and suitable for project-scale use. Pandas and NumPy assist with data preparation, while scikit-learn provides the main machine learning estimators used for forecasting.")
    add_paragraph(doc, "The frontend uses HTML templates, CSS styling, Jinja2 rendering, and Chart.js for graphical presentation. TensorFlow is treated as an optional dependency for deep learning, which means the application can still function correctly when it is not available. This approach preserves flexibility without weakening the core user experience.")
    add_heading(doc, "Technology Components", 2)
    add_bullet_list(
        doc,
        [
            "Python and Flask for backend routing and business logic.",
            "SQLite for storing users and transaction records.",
            "Pandas and NumPy for dataset cleanup and monthly aggregation.",
            "Scikit-learn for Linear Regression and Random Forest forecasting.",
            "TensorFlow as an optional deep learning extension.",
            "HTML, CSS, Jinja2, and Chart.js for the presentation layer.",
        ],
    )

    add_heading(doc, "CHAPTER 6: IMPLEMENTATION", 1)
    add_paragraph(doc, "Implementation is organized around the main functional modules of the application. The authentication module supports signup, login, session storage, and logout workflows. Passwords are handled securely using hashing before storage. A request hook loads the current user from session state on every protected route, making access control simple and consistent.")
    add_paragraph(doc, "The transaction management module performs create, update, read, and delete operations on expense records. Validation rules prevent empty fields, invalid categories, negative values, and future dates. Once a transaction is accepted, the related user cache is invalidated so that the dashboard and forecast modules always use fresh data.")
    add_paragraph(doc, "The dashboard module summarizes total income, total expense, balance, category breakdown, and monthly spending series. The forecasting module converts expense records into monthly totals and evaluates available models. When model execution is not possible, the system falls back to recent averages, preserving continuity instead of exposing the user to a broken experience.")
    add_paragraph(doc, "The AI insights module operates fully locally. It examines recent spending patterns, top categories, monthly direction changes, and forecast outcomes, then returns short guidance statements. Because the logic is deterministic and offline-friendly, the system remains easy to demonstrate and does not depend on external services.")

    add_heading(doc, "CHAPTER 7: TESTING AND RESULTS", 1)
    add_paragraph(doc, "Testing was carried out at functional, integration, and result-validation levels. Functional testing covered authentication flows, transaction validation, editing and deletion of records, and safe route access. Integration testing focused on whether transaction updates immediately influenced dashboard summaries and forecast generation. Result validation used the prepared monthly expense series and compared model outputs against held-out observations.")
    add_paragraph(
        doc,
        f"The available evaluation dataset contained {metrics['dataset']['input_rows']} input rows, {metrics['dataset']['analysis_rows']} cleaned analysis rows, and {metrics['dataset']['monthly_points']} monthly points for modeling.",
    )
    add_heading(doc, "7.1 Model Comparison Table", 2)
    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header_cells = table.rows[0].cells
    headers = ["Model", "MAE", "RMSE", "R2", "Training Time (s)", "Prediction Time (s)"]
    for cell, label in zip(header_cells, headers):
        cell.text = label
    for row in metrics["comparison_table"]:
        cells = table.add_row().cells
        values = [
            row["Model"],
            f"{row['MAE']:.2f}",
            f"{row['RMSE']:.2f}",
            f"{row['R2']:.4f}",
            f"{row['Training Time']:.4f}",
            f"{row['Prediction Time']:.4f}",
        ]
        for cell, value in zip(cells, values):
            cell.text = value
    add_paragraph(doc, f"The results show that {metrics['best_model']} performed better than the other evaluated models on the available monthly test window. The optional LSTM path was skipped in the recorded analysis because TensorFlow support was not available at that time.", space_after=8)
    add_heading(doc, "7.2 Result Figures", 2)
    add_figure(doc, CHARTS_DIR / "accuracy_comparison.png", "Figure 5: Accuracy comparison of evaluated forecasting models.")
    add_figure(doc, CHARTS_DIR / "actual_vs_predicted_linear_regression.png", "Figure 6: Actual versus predicted values for Linear Regression.")
    add_figure(doc, CHARTS_DIR / "actual_vs_predicted_random_forest_regressor.png", "Figure 7: Actual versus predicted values for Random Forest Regressor.")

    add_heading(doc, "CHAPTER 8: SYSTEM SCREENSHOTS", 1)
    add_paragraph(doc, "The following spaces are intentionally reserved for final application screenshots. They can be replaced with real captures from the running system during the final print or viva submission stage.")
    add_figure(doc, ASSETS_DIR / "placeholder_dashboard.png", "Figure 8: Reserved space for dashboard screenshot.")
    add_figure(doc, ASSETS_DIR / "placeholder_expenses.png", "Figure 9: Reserved space for expenses page screenshot.")
    add_figure(doc, ASSETS_DIR / "placeholder_forecast.png", "Figure 10: Reserved space for forecast page screenshot.")

    add_heading(doc, "CHAPTER 9: ADVANTAGES, LIMITATIONS, AND FUTURE SCOPE", 1)
    add_paragraph(doc, "The major advantage of the system is reliability. Forecast output does not disappear when model conditions are weak because a fallback estimate is always available. The application also keeps the user interface simple, which makes it more approachable than highly technical analytics tools. Another strength is the clean separation between data storage, forecasting logic, and insight generation.")
    add_paragraph(doc, "The main limitations are linked to data quantity and project scale. Forecast quality depends on the amount and diversity of historical expense data. SQLite is suitable for academic and small-scale use, but it is not intended for large enterprise workloads. Insight quality is also bounded by the available monthly history because the guidance layer operates on observed spending trends.")
    add_paragraph(doc, "Future enhancements could include exportable reports, category-wise budget targets, overspending alerts, multilingual support, and more advanced forecasting workflows. These improvements can be layered onto the current architecture without disrupting the existing core modules.")

    add_heading(doc, "CHAPTER 10: CONCLUSION", 1)
    add_paragraph(doc, "The AI Budget Planner & Expense Forecasting System demonstrates how a practical personal finance application can be built by combining secure transaction management, dashboard analytics, and predictive modeling. The project maintains a clear balance between technical capability and usability: users can manage their records easily, view their current financial state, and receive forecast-supported guidance without being exposed to unnecessary complexity.")
    add_paragraph(doc, "By using a layered prediction approach with machine learning, optional deep learning, and fallback logic, the application remains dependable even under limited-resource conditions. This makes it suitable both as a final-year academic project and as a meaningful prototype for real personal budgeting use.")

    add_heading(doc, "REFERENCES", 1)
    add_bullet_list(
        doc,
        [
            "Flask Documentation. Pallets Projects. https://flask.palletsprojects.com/",
            "Scikit-learn Documentation. https://scikit-learn.org/",
            "TensorFlow Documentation. https://www.tensorflow.org/",
            "Chart.js Documentation. https://www.chartjs.org/",
            "Project source files: app.py, db.py, utils.py, model_analysis_service.py, and related templates.",
        ],
    )


def add_footer_page_numbers(doc: Document):
    for section in doc.sections:
        footer = section.footer
        para = footer.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_number(para)


def main():
    if TARGET_DOC.exists():
        shutil.copy2(TARGET_DOC, BACKUP_DOC)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    doc = Document()
    set_document_defaults(doc)
    build_cover(doc)
    build_front_matter(doc)
    build_contents(doc)
    build_list_of_figures(doc)
    build_chapters(doc, metrics)
    add_footer_page_numbers(doc)

    doc.save(GENERATED_DOC)
    shutil.copy2(GENERATED_DOC, TARGET_DOC)


if __name__ == "__main__":
    main()
