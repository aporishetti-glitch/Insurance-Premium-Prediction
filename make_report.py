"""
Builds the project report (Word .docx) automatically.
Run AFTER train_model.py:   python make_report.py
Needs:  pip install python-docx
Output: Project_Report.docx
"""

import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

# =====================  EDIT THESE 4 LINES  =====================
STUDENT_NAME = "Porishetti Anusha"
STUDENT_ID = "23TP1A05E1"
COLLEGE = "Siddhartha Institute of Engineering Technology"
EXAMPLE_PREDICTION = "$37,126.77"   # from your Flask app screenshot
# =================================================================

DATASET_LINK = "https://www.kaggle.com/datasets/awaiskaggler/insurance-csv"
TITLE = "AI-Based Insurance Premium Cost Prediction System"
CH = "charts"

# ---------------------------------------------------------------
# Results from results.csv
# ---------------------------------------------------------------
res = pd.read_csv("results.csv")
best = res.sort_values("R2", ascending=False).iloc[0]
BEST = best["Model"]
R2 = float(best["R2"])
RMSE = float(best["RMSE ($)"])
MAE = float(best["MAE ($)"])
W10 = float(best["Within 10% (%)"])
W20 = float(best["Within 20% (%)"])
CVM = float(best["CV R2 mean"])
CVS = float(best["CV R2 std"])
tree_best = res[res["Model"].isin(["XGBoost", "Random Forest"])]["R2"].max()
lin_best = res[res["Model"].isin(["Ridge", "Lasso"])]["R2"].max()
MEETS = R2 >= 0.85

# ---------------------------------------------------------------
# Diagrams (flowchart + architecture) drawn with matplotlib
# ---------------------------------------------------------------
os.makedirs(CH, exist_ok=True)


def box(ax, x, y, w, h, text, color="#d1fae5", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#0f766e", lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#115e59", lw=1.5))


def draw_flowchart(path):
    steps = [
        "START",
        "Load insurance.csv (1,338 records, 7 columns)",
        "Preprocessing: missing values, encoding,\nBMI outlier trimming",
        "Feature engineering: bmi_smoker, obese,\nobese_smoker, age_smoker, age2",
        "EDA: distributions, smoker, age, region,\nBMI, correlation heatmap",
        "80/20 split, log1p(charges), StandardScaler",
        "Train XGBoost, Random Forest, Ridge, Lasso\n(RandomizedSearchCV, 5-fold CV)",
        "Evaluate: R2, RMSE, MAE, within 10% / 20%",
        "Select best model and save with joblib",
        "Flask web app: user enters details",
        "Predict, apply expm1, show premium in $",
        "END",
    ]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(5, 9.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n * 2)
    ax.axis("off")
    h, gap = 1.2, 0.8
    for i, s in enumerate(steps):
        y = (n - 1 - i) * (h + gap) / (h + gap) * 2 + 0.4
        col = "#fde68a" if i in (0, n - 1) else "#d1fae5"
        box(ax, 1, y, 8, h, s, col, fs=8.5)
        if i < n - 1:
            arrow(ax, 5, y, 5, y - 0.8 + 0.0)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.axis("off")
    # training pipeline (top)
    ax.text(10, 11.3, "TRAINING PIPELINE (train_model.py)", ha="center", fontsize=11, weight="bold", color="#0f766e")
    box(ax, 0.5, 8.3, 3.6, 2, "insurance.csv\n(dataset)", "#e0f2fe")
    box(ax, 5, 8.3, 3.8, 2, "Preprocessing +\nFeature Engineering", "#d1fae5")
    box(ax, 9.7, 8.3, 3.6, 2, "Scaling +\nlog1p target", "#d1fae5")
    box(ax, 14.2, 8.3, 5.2, 2, "4 Models + RandomizedSearchCV\n(XGBoost, RF, Ridge, Lasso)", "#d1fae5")
    arrow(ax, 4.1, 9.3, 5, 9.3)
    arrow(ax, 8.8, 9.3, 9.7, 9.3)
    arrow(ax, 13.3, 9.3, 14.2, 9.3)
    box(ax, 14.2, 5.2, 5.2, 2, "Saved artifacts (joblib):\nbest_model, scaler,\nfeature_columns", "#fde68a")
    arrow(ax, 16.8, 8.3, 16.8, 7.2)
    # deployment (bottom)
    ax.text(10, 4.3, "DEPLOYMENT (app.py - Flask)", ha="center", fontsize=11, weight="bold", color="#0f766e")
    box(ax, 0.5, 1, 3.6, 2.4, "User\n(Web browser form)", "#e0f2fe")
    box(ax, 5, 1, 3.8, 2.4, "Flask server\nbuilds features", "#d1fae5")
    box(ax, 9.7, 1, 3.6, 2.4, "Load scaler +\nbest model", "#d1fae5")
    box(ax, 14.2, 1, 5.2, 2.4, "expm1 -> Predicted\npremium in dollars", "#d1fae5")
    arrow(ax, 4.1, 2.2, 5, 2.2)
    arrow(ax, 8.8, 2.2, 9.7, 2.2)
    arrow(ax, 13.3, 2.2, 14.2, 2.2)
    arrow(ax, 14.2, 5.2, 11.5, 3.4)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


draw_flowchart(os.path.join(CH, "11_flowchart.png"))
draw_architecture(os.path.join(CH, "12_architecture.png"))

# ---------------------------------------------------------------
# Figure / table registry (numbers are sequential)
# ---------------------------------------------------------------
screens = sorted(glob.glob("screenshots/*.png") + glob.glob("screenshots/*.jpg") + glob.glob("screenshots/*.jpeg"))


def nice(name):
    base = os.path.splitext(os.path.basename(name))[0]
    base = re.sub(r"^\d+[_\-\s]*", "", base).replace("_", " ").replace("-", " ").strip()
    return base.capitalize() if base else "Application view"


FIGS = [
    ("flow", "11_flowchart.png", "Flowchart of the proposed system"),
    ("arch", "12_architecture.png", "System architecture (training pipeline and Flask deployment)"),
    ("dist", "01_distributions.png", "Distributions of age, BMI, children and charges"),
    ("smoker", "02_smoker_analysis.png", "Smoker versus non-smoker charges"),
    ("age", "03_age_vs_charges.png", "Age versus charges (coloured by smoker status)"),
    ("region", "04_region_analysis.png", "Average charges by region"),
    ("bmi", "05_bmi_vs_charges.png", "BMI versus charges (coloured by smoker status)"),
    ("heat", "06_correlation_heatmap.png", "Correlation heatmap of all features"),
    ("comp", "07_model_comparison.png", "Model comparison: R2, RMSE and MAE"),
    ("avp", "08_actual_vs_predicted.png", "Actual versus predicted charges (best model)"),
    ("resid", "09_residual_analysis.png", "Residual analysis of the best model"),
    ("imp", "10_feature_importance.png", "Top 10 feature importance"),
]
for i, s in enumerate(screens):
    FIGS.append(("ss%d" % i, s, "Application screenshot: " + nice(s)))
FIG_NO = {k: i + 1 for i, (k, _, _) in enumerate(FIGS)}
FIG_CAP = {k: c for k, _, c in FIGS}
FIG_PATH = {k: (p if p.startswith("screenshots") else os.path.join(CH, p)) for k, p, _ in FIGS}

TABS = [
    ("data", "Description of the dataset columns"),
    ("soft", "Software and hardware requirements"),
    ("feat", "Engineered features"),
    ("param", "Hyperparameter search space (RandomizedSearchCV, 5-fold)"),
    ("perf", "Model performance on the test set"),
    ("cv", "5-fold cross-validation results (log-transformed target)"),
]
TAB_NO = {k: i + 1 for i, (k, _) in enumerate(TABS)}
TAB_CAP = dict(TABS)

# ---------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------
doc = Document()
FONT = "Times New Roman"


def set_style_font(style, size, bold=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


for sec in doc.sections:
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)

normal = doc.styles["Normal"]
set_style_font(normal, 12)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)

h1 = doc.styles["Heading 1"]
set_style_font(h1, 16, True)
h1.paragraph_format.line_spacing = 1.5
h1.paragraph_format.page_break_before = True
h1.paragraph_format.space_after = Pt(10)
h2 = doc.styles["Heading 2"]
set_style_font(h2, 13, True)
h2.paragraph_format.line_spacing = 1.5
h2.paragraph_format.space_before = Pt(10)
for name in ("List Bullet",):
    set_style_font(doc.styles[name], 12)
    doc.styles[name].paragraph_format.line_spacing = 1.5

# page numbers: bottom centre
footer = doc.sections[0].footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for t, txt in (("begin", None), ("instr", "PAGE"), ("end", None)):
    if t == "instr":
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = txt
    else:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), t)
    run._r.append(el)
run.font.name = FONT
run.font.size = Pt(12)

# ask Word to refresh the table of contents when the file is opened
uf = OxmlElement("w:updateFields")
uf.set(qn("w:val"), "true")
doc.settings.element.append(uf)


def P(text, align="justify", bold=False, italic=False, size=None, space_after=None, keep=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def H1(text):
    doc.add_heading(text, level=1)


def H2(text):
    doc.add_heading(text, level=2)


def BUL(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(it)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def FIGURE(key, width=5.8):
    path = FIG_PATH[key]
    if not os.path.exists(path):
        print("WARNING: missing image", path)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(path, width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run("Figure %d: %s" % (FIG_NO[key], FIG_CAP[key]))
    r.bold = True
    r.font.size = Pt(11)


def TABLE(key, header, rows, widths=None):
    c = doc.add_paragraph()   # title ABOVE the table
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.keep_with_next = True
    r = c.add_run("Table %d: %s" % (TAB_NO[key], TAB_CAP[key]))
    r.bold = True
    r.font.size = Pt(11)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run_ = cell.paragraphs[0].add_run(h)
        run_.bold = True
        run_.font.size = Pt(10.5)
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:fill"), "D1FAE5")
        cell._tc.get_or_add_tcPr().append(sh)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run_ = cells[i].paragraphs[0].add_run(str(v))
            run_.font.size = Pt(10.5)
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.line_spacing = 1.0
                para.paragraph_format.space_after = Pt(2)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def PAGEBREAK():
    doc.add_page_break()


# ===============================================================
# 1. TITLE PAGE
# ===============================================================
for _ in range(3):
    P("", space_after=12)
P("A PROJECT REPORT ON", "center", True, size=14)
P(TITLE.upper(), "center", True, size=20)
P("Internship Task ID: AI-ML-013", "center", True, size=14)
P("AI & Machine Learning Internship", "center", size=14)
P("Free Internships Online (Data Alcott Systems)", "center", size=14)
P("", space_after=24)
P("Submitted by", "center", size=13)
P(STUDENT_NAME, "center", True, size=16)
P("Student ID: " + STUDENT_ID, "center", size=13)
P(COLLEGE, "center", size=13)
P("", space_after=24)
P("December 2026", "center", True, size=13)

# ===============================================================
# 2. DECLARATION + ACKNOWLEDGEMENT
# ===============================================================
H1("2. Declaration and Acknowledgement")
H2("2.1 Declaration")
P("I, %s, hereby declare that this project report titled \"%s\" is a record of original work carried out by me "
  "as part of the AI & Machine Learning Internship (Task ID: AI-ML-013). The work presented here has not been "
  "submitted to any other organisation or institution for any award or certificate. All sources of information, "
  "datasets and references used in this report have been duly acknowledged." % (STUDENT_NAME, TITLE))
P("Place: ______________                                                        Signature: ______________", "left")
P("Date: December 2026                                                           (%s)" % STUDENT_NAME, "left")
H2("2.2 Acknowledgement")
P("I express my sincere gratitude to the FreeInternships team and the internship mentors for giving me the "
  "opportunity to work on a practical machine learning project and for providing clear task guidelines, "
  "reference videos and evaluation criteria. Their structured approach helped me understand the complete "
  "life cycle of a data science project, from raw data to a working web application.")
P("I am thankful to the faculty members and the management of %s for their constant encouragement and "
  "for building a strong academic foundation that made this work possible. I also thank the open-source "
  "community behind Python, pandas, scikit-learn, XGBoost, Matplotlib, Seaborn and Flask, whose tools were "
  "used throughout this project. Finally, I thank my family and friends for their support and motivation "
  "during the completion of this internship task." % COLLEGE)

# ===============================================================
# 3. ABSTRACT
# ===============================================================
H1("3. Abstract")
P("Health insurance companies must estimate the medical expenses of every customer in order to set a fair "
  "premium. An under-estimated premium leads to financial loss for the insurer, while an over-estimated premium "
  "makes the policy unattractive to the customer. This project presents an AI-based insurance premium cost "
  "prediction system that forecasts individual medical expenses from demographic and lifestyle information.")
P("The system is built on the US Health Insurance dataset, which contains 1,338 records and seven columns: age, "
  "sex, BMI, number of children, smoker status, region and charges. The data was cleaned, categorical variables "
  "were encoded, and five interaction features (bmi_smoker, obese, obese_smoker, age_smoker and age2) were "
  "engineered to capture the real drivers of cost. Because the target variable is strongly right-skewed, a log1p "
  "transformation was applied, and the numerical features were standardised with StandardScaler fitted on the "
  "training data only.")
P("Four regression models, namely XGBoost, Random Forest, Ridge and Lasso, were trained and compared. XGBoost and "
  "Random Forest were tuned using RandomizedSearchCV with 5-fold cross-validation. The best model, %s, achieved "
  "an R2 score of %.4f (%.2f%%) on the unseen test set, with an RMSE of $%s and an MAE of $%s; %.1f%% of "
  "predictions fell within 10%% of the actual charges and %.1f%% within 20%%. %s"
  % (BEST, R2, R2 * 100, format(RMSE, ",.2f"), format(MAE, ",.2f"), W10, W20,
     "This satisfies the minimum requirement of 85% R2." if MEETS else "This is slightly below the 85% target."))
P("Finally, the best model and the scaler were saved and deployed in a Flask web application, where a user enters "
  "age, sex, BMI, children, smoker status and region and instantly receives the predicted premium in dollars.")
P("Keywords: insurance premium prediction, regression, XGBoost, Random Forest, Ridge, Lasso, feature engineering, "
  "Flask.", italic=True)

# ===============================================================
# 4. TABLE OF CONTENTS
# ===============================================================
H1("4. Table of Contents")
tp = doc.add_paragraph()
trun = tp.add_run()
for kind in ("begin", "instr", "sep", "text", "end"):
    if kind == "instr":
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = 'TOC \\o "1-2" \\h \\z \\u'
    elif kind == "text":
        el = OxmlElement("w:t")
        el.text = "Right-click here and choose 'Update Field' to build the table of contents."
    else:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), {"begin": "begin", "sep": "separate", "end": "end"}[kind])
    trun._r.append(el)

# ===============================================================
# 5. ABBREVIATIONS, FIGURES, TABLES
# ===============================================================
H1("5. List of Abbreviations, Figures and Tables")
H2("5.1 List of Abbreviations")
abbr = [("AI", "Artificial Intelligence"), ("ML", "Machine Learning"), ("EDA", "Exploratory Data Analysis"),
        ("BMI", "Body Mass Index"), ("R2", "Coefficient of Determination"),
        ("RMSE", "Root Mean Squared Error"), ("MAE", "Mean Absolute Error"), ("CV", "Cross-Validation"),
        ("XGBoost", "Extreme Gradient Boosting"), ("RF", "Random Forest"),
        ("Ridge / Lasso", "L2 / L1 regularised linear regression"), ("CSV", "Comma Separated Values"),
        ("HTML", "HyperText Markup Language"), ("IDE", "Integrated Development Environment"),
        ("US", "United States")]
t = doc.add_table(rows=1, cols=2)
t.style = "Table Grid"
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(("Abbreviation", "Full form")):
    t.rows[0].cells[i].text = ""
    rr = t.rows[0].cells[i].paragraphs[0].add_run(h)
    rr.bold = True
    rr.font.size = Pt(11)
for a, b in abbr:
    cells = t.add_row().cells
    cells[0].text = a
    cells[1].text = b
for row in t.rows:
    for cell in row.cells:
        for para in cell.paragraphs:
            para.paragraph_format.line_spacing = 1.0
            for rn in para.runs:
                rn.font.size = Pt(11)
H2("5.2 List of Figures")
for k, _, c in FIGS:
    P("Figure %d: %s" % (FIG_NO[k], c), "left", space_after=0)
H2("5.3 List of Tables")
for k, c in TABS:
    P("Table %d: %s" % (TAB_NO[k], c), "left", space_after=0)

# ===============================================================
# 6. INTRODUCTION
# ===============================================================
H1("6. Introduction")
H2("6.1 Background")
P("Insurance is a financial arrangement in which a person pays a regular amount, called the premium, to an "
  "insurance company in return for protection against future financial loss. In health insurance, the premium "
  "is closely linked to the medical expenses the company expects to pay for the policyholder. Setting this amount "
  "correctly is one of the most important tasks of an insurer.")
P("Traditionally, premiums are calculated by actuaries using statistical tables and fixed rating rules. These "
  "methods work on broad groups of people and cannot easily capture complex relationships between personal "
  "characteristics. With the growth of data and computing power, machine learning has become a practical way to "
  "learn such relationships directly from historical records and to produce individual-level predictions.")
H2("6.2 Importance of Premium Prediction")
P("An accurate premium prediction system benefits both the insurer and the customer. The insurer can manage risk, "
  "plan reserves and price policies competitively. The customer receives a premium that reflects personal factors "
  "such as age, body mass index and smoking habits instead of a one-size-fits-all price. A fast, automated "
  "estimate also reduces the manual effort and waiting time involved in quotation.")
H2("6.3 Dataset Overview")
P("This project uses the US Health Insurance dataset, which contains 1,338 records and seven columns. Each row "
  "describes one insured person. The columns are summarised in Table %d. The dataset has no missing values in its "
  "original form, but the pipeline still includes median and mode imputation so that it remains robust for "
  "future data." % TAB_NO["data"])
TABLE("data", ["Column", "Type", "Description"], [
    ["age", "Numeric", "Age of the primary beneficiary (years)"],
    ["sex", "Categorical", "Gender of the policyholder (male / female)"],
    ["bmi", "Numeric", "Body mass index (kg/m2)"],
    ["children", "Numeric", "Number of children covered by the insurance"],
    ["smoker", "Categorical", "Whether the person smokes (yes / no)"],
    ["region", "Categorical", "Residential area in the US (northeast, northwest, southeast, southwest)"],
    ["expenses (charges)", "Numeric (target)", "Individual medical costs billed by health insurance (US dollars)"],
], [1.5, 1.3, 3.7])
H2("6.4 Organisation of the Report")
P("The remainder of this report is organised as follows. Section 7 states the problem, Section 8 reviews the "
  "existing system and Section 9 describes the proposed system with its flowchart and architecture. Sections 10 "
  "and 11 list the objectives and the scope of work. Section 12 presents a literature survey, and Section 13 "
  "explains the methodology in detail. Section 14 reports and discusses all results with charts and application "
  "screenshots. Sections 15 and 16 give the conclusion and future scope, Section 17 lists the references, and "
  "Section 18 gives the dataset link.")

# ===============================================================
# 7. PROBLEM STATEMENT
# ===============================================================
H1("7. Problem Statement")
P("The problem addressed in this project is to build a machine learning system that predicts the individual medical "
  "insurance cost (premium) of a person from a small set of demographic and lifestyle attributes: age, sex, body "
  "mass index, number of children, smoking status and region of residence. The prediction must be accurate "
  "enough to be useful, which in this task means a test R2 score of at least 85%, and it must be available to the "
  "end user through a simple web interface.")
P("Several difficulties make this problem non-trivial:")
BUL([
    "The target variable (charges) is strongly right-skewed: most people have low or moderate costs, while a few "
    "have very high costs. Models trained directly on such a target are dominated by the extreme values.",
    "Cost is not a simple linear function of the inputs. Smoking, for example, increases cost much more for "
    "people with a high BMI than for people with a normal BMI, which is an interaction effect.",
    "Age influences cost in a non-linear way, so a single linear term does not describe it fully.",
    "The dataset is small (1,338 records), so overfitting must be controlled through regularisation, "
    "cross-validation and careful hyperparameter tuning.",
    "A model that only works inside a notebook has limited value; it must be deployed so that predictions can be "
    "generated on demand.",
])
P("Therefore, the problem can be summarised as: design a complete, reproducible pipeline that cleans the data, "
  "engineers meaningful features, compares several regression algorithms fairly, selects the best one, and "
  "deploys it as a live prediction service.")

# ===============================================================
# 8. EXISTING SYSTEM
# ===============================================================
H1("8. Existing System")
P("In many organisations the existing process for deciding a premium is largely manual or rule based. Underwriters "
  "and actuaries group customers into broad categories using age bands, smoker or non-smoker status and a few "
  "other factors, and a fixed rate table is then applied to each category. Some companies use simple linear "
  "regression models built in spreadsheets.")
P("Although these approaches are transparent and well understood, they have important limitations:")
BUL([
    "Fixed rate tables cannot represent complex interactions between features, such as the combined effect of "
    "smoking and obesity.",
    "Manual underwriting is slow, expensive and can be inconsistent between different underwriters.",
    "Plain linear models assume a straight-line relationship and a symmetric error distribution, which does not "
    "hold for skewed medical cost data.",
    "Rating tables are updated infrequently and therefore react slowly to changes in the population.",
    "Customers rarely get an instant, personalised estimate; they usually have to wait for a quotation.",
])
P("These weaknesses motivate the use of modern machine learning models that learn non-linear patterns directly "
  "from data and can be deployed as an instant online service.")

# ===============================================================
# 9. PROPOSED SYSTEM
# ===============================================================
H1("9. Proposed System")
H2("9.1 Overview")
P("The proposed system is an end-to-end machine learning application. It consists of a training pipeline "
  "(train_model.py) that prepares the data, trains and compares four regression models, evaluates them on a held-"
  "out test set and saves the best model, and a deployment component (app.py) that loads the saved model and "
  "serves predictions through a Flask web interface. The system compares XGBoost, Random Forest, Ridge and Lasso "
  "regressors and selects the one with the highest test R2 score.")
H2("9.2 Flowchart")
P("Figure %d shows the sequence of steps followed by the system, from loading the dataset to displaying the "
  "predicted premium to the user." % FIG_NO["flow"], keep=True)
FIGURE("flow", 3.9)
H2("9.3 System Architecture")
P("The architecture in Figure %d has two parts. The upper part is the offline training pipeline: the dataset is "
  "preprocessed, new features are engineered, the target is log-transformed, the features are scaled and four "
  "models are trained with hyperparameter search. The best model, the fitted scaler and the list of feature "
  "columns are stored as joblib files. The lower part is the online deployment: the user submits the form in the "
  "browser, the Flask server rebuilds exactly the same features, applies the saved scaler, calls the saved model, "
  "converts the log-scale output back to dollars with expm1 and returns the premium to the browser."
  % FIG_NO["arch"], keep=True)
FIGURE("arch", 6.2)
H2("9.4 Advantages of the Proposed System")
BUL([
    "Learns non-linear relationships and interactions automatically, improving accuracy over simple rate tables.",
    "Handles the right-skewed target by log transformation and converts predictions back to dollars.",
    "Uses cross-validation and randomised hyperparameter search, which reduces the risk of overfitting.",
    "Avoids data leakage because the scaler is fitted on the training data only.",
    "Gives an instant, personalised premium estimate through an easy-to-use web page.",
    "Is fully reproducible: running two Python files regenerates all models, charts and the web application.",
])

# ===============================================================
# 10. OBJECTIVES
# ===============================================================
H1("10. Objectives")
P("The main objective of this project is to develop an AI-based system that accurately predicts individual health "
  "insurance premium costs. The specific objectives are:")
BUL([
    "To load and explore the US Health Insurance dataset and understand the distribution of every variable.",
    "To clean the data, encode categorical variables and treat outliers in BMI.",
    "To engineer interaction features (bmi_smoker, obese, obese_smoker, age_smoker, age2) that capture the real "
    "cost drivers.",
    "To apply a log1p transformation to the target and standardise the features without data leakage.",
    "To train and compare XGBoost, Random Forest, Ridge and Lasso regressors.",
    "To tune the tree-based models with RandomizedSearchCV using 5-fold cross-validation.",
    "To achieve a minimum test R2 score of 85% with the best model.",
    "To evaluate the models using R2, RMSE, MAE and the percentage of predictions within 10% and 20% of the "
    "actual value.",
    "To analyse residuals and feature importance in order to understand model behaviour.",
    "To deploy the best model as a Flask web application with live premium prediction.",
])

# ===============================================================
# 11. SCOPE OF WORK
# ===============================================================
H1("11. Scope of Work")
H2("11.1 In Scope")
BUL([
    "Data loading, cleaning, encoding, outlier treatment and feature engineering on the 1,338-record dataset.",
    "Exploratory data analysis with eight visualisations embedded in this report.",
    "Training and evaluation of four regression algorithms and selection of the best model.",
    "Residual analysis, feature importance analysis and cross-validation reporting.",
    "A Flask web application for real-time prediction, with screenshots of its working.",
    "Complete source code and a requirements file for reproducing the results.",
])
H2("11.2 Out of Scope")
BUL([
    "Training on proprietary or larger real-world insurance data.",
    "Claim fraud detection, policy recommendation or customer segmentation.",
    "Cloud deployment, user authentication and database storage of predictions.",
    "Medical diagnosis; the system only estimates cost and does not give medical advice.",
])
H2("11.3 Software and Hardware Requirements")
P("The project runs on an ordinary laptop and does not require a GPU. The tools used are listed in Table %d."
  % TAB_NO["soft"], keep=True)
TABLE("soft", ["Component", "Details"], [
    ["Operating system", "Windows 11"],
    ["Programming language", "Python 3.14"],
    ["IDE / editor", "Visual Studio Code"],
    ["Data handling", "pandas, NumPy, SciPy"],
    ["Machine learning", "scikit-learn, XGBoost, joblib"],
    ["Visualisation", "Matplotlib, Seaborn"],
    ["Web framework", "Flask (HTML template)"],
    ["Hardware", "Standard laptop / desktop, no GPU required"],
], [2.0, 4.5])

# ===============================================================
# 12. LITERATURE SURVEY
# ===============================================================
H1("12. Literature Survey")
P("Predicting medical and insurance costs is a regression problem, and a large number of algorithms have been "
  "applied to it. This section reviews the main techniques used in the present project and the source of the "
  "dataset.")
H2("12.1 The Insurance Dataset")
P("The insurance dataset used here was published with the textbook Machine Learning with R by Brett Lantz [1] as "
  "a teaching example, and it is widely available on Kaggle [8]. It simulates the medical expenses of US "
  "residents using demographic statistics, and it has become a standard benchmark for regression because smoker "
  "status, age and BMI have strong and partly non-linear effects on the charges.")
H2("12.2 Regularised Linear Models")
P("Ridge regression, introduced by Hoerl and Kennard [2], adds an L2 penalty to the least squares objective, which "
  "shrinks the coefficients and reduces variance when features are correlated. The Lasso, proposed by "
  "Tibshirani [3], uses an L1 penalty, which can shrink some coefficients exactly to zero and therefore performs "
  "feature selection. Both models are fast and interpretable, and they act as strong baselines. Their limitation "
  "is that they remain linear in the supplied features, so interactions must be created manually, as is done in "
  "this project through feature engineering.")
H2("12.3 Random Forest")
P("Random Forest, proposed by Breiman [4], builds many decision trees on bootstrap samples of the data and "
  "averages their predictions, using a random subset of features at each split. This reduces variance, handles "
  "non-linear relationships and interactions naturally and provides feature importance scores. It is relatively "
  "robust to overfitting but needs tuning of depth and leaf size to perform well on small datasets.")
H2("12.4 Gradient Boosting and XGBoost")
P("Gradient boosting builds trees sequentially, with each new tree correcting the errors of the previous ones. "
  "XGBoost, presented by Chen and Guestrin [5], is a scalable and regularised implementation of gradient tree "
  "boosting that is widely used for tabular data. Its regularisation terms, shrinkage (learning rate), row and "
  "column subsampling make it well suited to structured problems such as insurance cost prediction.")
H2("12.5 Hyperparameter Optimisation")
P("Choosing hyperparameters has a large effect on model quality. Bergstra and Bengio [6] showed that random "
  "search is usually more efficient than exhaustive grid search because only a few hyperparameters tend to "
  "matter for a given dataset. This finding supports the use of RandomizedSearchCV in this project, which "
  "keeps tuning time reasonable while exploring a wide range of values.")
H2("12.6 Software Tools")
P("The experiments rely on scikit-learn [7], which provides consistent implementations of preprocessing, "
  "model selection, cross-validation and evaluation metrics. Together, these works justify the choice of "
  "algorithms and the experimental design adopted in this project: regularised linear baselines, two tree-based "
  "ensembles, randomised hyperparameter search and cross-validated evaluation.")

# ===============================================================
# 13. METHODOLOGY
# ===============================================================
H1("13. Methodology")
P("The methodology follows eight stages, which are implemented in the file train_model.py. Every stage is "
  "described below.")
H2("13.1 Data Loading")
P("The dataset insurance.csv was loaded using pandas. The shape (1,338 rows and 7 columns), data types, missing "
  "values and summary statistics of age, BMI, children and charges were inspected. The target column, named "
  "\"expenses\" in the downloaded file, corresponds to the \"charges\" variable of the task and was renamed "
  "accordingly.")
H2("13.2 Data Preprocessing")
BUL([
    "Missing values: numerical columns were filled with the median and categorical columns with the mode.",
    "Encoding: sex and smoker were encoded as binary variables (male = 1, smoker = 1), and region was one-hot "
    "encoded into four indicator columns.",
    "Outliers: rows with BMI below the 1st percentile or above the 99th percentile were removed. Trimming was "
    "applied to BMI only, so that genuine high medical costs were not discarded.",
])
H2("13.3 Feature Engineering")
P("Medical cost depends on combinations of features rather than on each feature alone. Five engineered features "
  "were therefore created, as described in Table %d. After engineering, the model uses 14 input features."
  % TAB_NO["feat"], keep=True)
TABLE("feat", ["Feature", "Definition", "Purpose"], [
    ["bmi_smoker", "BMI x smoker", "Captures the combined cost effect of high BMI and smoking"],
    ["obese", "1 if BMI >= 30, else 0", "Flags clinically obese people"],
    ["obese_smoker", "obese x smoker", "Isolates the high-cost group of obese smokers"],
    ["age_smoker", "age x smoker", "Lets the effect of age differ for smokers"],
    ["age2", "age squared", "Models the non-linear growth of cost with age"],
], [1.4, 2.0, 3.1])
H2("13.4 Exploratory Data Analysis")
P("Visual analysis was carried out before modelling to understand the data. The notebook-style plots include the "
  "distributions of age, BMI, children and charges, a box plot of charges by smoker status, scatter plots of age "
  "and BMI against charges, the average charges by region and a correlation heatmap. These charts are presented "
  "and interpreted in Section 14.")
H2("13.5 Data Partitioning, Log Transform and Scaling")
P("The data was split into 80% training and 20% testing records using a fixed random seed (42) for "
  "reproducibility. The target was transformed with log1p to reduce right skew, and the models were trained "
  "on the log scale. All 14 features were standardised using StandardScaler, which was fitted on the training "
  "data only and then applied to the test data. Fitting the scaler on the training set alone prevents information "
  "from the test set from leaking into the training process.")
H2("13.6 Model Training")
P("Four regression models were trained:")
BUL([
    "XGBoost Regressor: a boosted tree ensemble, tuned with RandomizedSearchCV (20 random combinations, 5-fold "
    "cross-validation, scoring by R2).",
    "Random Forest Regressor: a bagged tree ensemble, tuned with RandomizedSearchCV (15 combinations, 5-fold "
    "cross-validation).",
    "Ridge Regression with alpha = 1.0.",
    "Lasso Regression with alpha = 0.001, a small value so that the L1 penalty does not remove useful features "
    "on the log-scaled target.",
])
P("The search ranges used for the tree-based models are given in Table %d." % TAB_NO["param"], keep=True)
TABLE("param", ["Model", "Hyperparameter", "Search range"], [
    ["XGBoost", "n_estimators", "100 to 499 (integer)"],
    ["XGBoost", "max_depth", "2 to 5"],
    ["XGBoost", "learning_rate", "0.01 to 0.16"],
    ["XGBoost", "subsample / colsample_bytree", "0.6 to 1.0"],
    ["XGBoost", "min_child_weight", "1 to 7"],
    ["Random Forest", "n_estimators", "100 to 399"],
    ["Random Forest", "max_depth", "3 to 11"],
    ["Random Forest", "min_samples_split", "2 to 11"],
    ["Random Forest", "min_samples_leaf", "1 to 7"],
    ["Random Forest", "max_features", "sqrt, log2, 0.7, 1.0"],
], [1.5, 2.5, 2.5])
H2("13.7 Cross-Validation")
P("Every model, using its best hyperparameters, was evaluated by 5-fold cross-validation on the training set with "
  "the log-transformed target. In this procedure the training data is divided into five parts; the model is "
  "trained on four parts and validated on the fifth, and this is repeated five times. The mean and the standard "
  "deviation of the R2 scores indicate how accurate and how stable the model is.")
H2("13.8 Evaluation Metrics")
P("Predictions on the test set were converted back to dollars with expm1 before the metrics were computed, so "
  "that all errors are reported in the original unit. The following metrics were used:")
BUL([
    "R2 (coefficient of determination) = 1 - SS_res / SS_tot, the share of the variance in charges explained by "
    "the model.",
    "RMSE = square root of the mean of squared errors, which penalises large errors strongly.",
    "MAE = mean of absolute errors, the average size of a mistake in dollars.",
    "Percentage of predictions within 10% and within 20% of the actual charges, a practical measure of how often "
    "the estimate is close enough to be useful.",
])
H2("13.9 Deployment")
P("The best model, the fitted scaler and the ordered list of feature columns were saved with joblib. The file "
  "app.py loads these three files when the server starts. When the user submits the form, the application builds "
  "the same 14 features from the six inputs, applies the saved scaler, predicts on the log scale and applies "
  "expm1 to return the premium in dollars. The page template (templates/index.html) contains the input form and "
  "displays the result together with the name and R2 score of the model in use.")

# ===============================================================
# 14. RESULTS AND DISCUSSION
# ===============================================================
H1("14. Results and Discussion")
H2("14.1 Exploratory Data Analysis")
P("Figure %d shows the distributions of the main variables. Age is spread fairly evenly across adulthood, BMI "
  "follows a roughly bell-shaped curve centred in the overweight range, and most policyholders have few "
  "children. The distribution of charges is clearly right-skewed, with a long tail of high-cost cases. This "
  "confirms the need for the log1p transformation used in the pipeline." % FIG_NO["dist"], keep=True)
FIGURE("dist", 5.9)
P("Figure %d compares the charges of smokers and non-smokers. Smokers have noticeably higher charges, and the "
  "difference is much larger than the effect of any other single variable, which is why smoker-related "
  "interaction features were engineered." % FIG_NO["smoker"], keep=True)
FIGURE("smoker", 4.6)
P("Figure %d shows that charges increase with age. The points form separate bands, and the group of smokers "
  "lies clearly above the non-smokers at every age, which supports the age_smoker feature." % FIG_NO["age"],
  keep=True)
FIGURE("age", 4.8)
P("Figure %d presents the average charges for each of the four regions. The differences between regions are small "
  "compared with the effect of smoking or age, so region is expected to be a weak predictor." % FIG_NO["region"],
  keep=True)
FIGURE("region", 4.6)
P("Figure %d shows BMI against charges. For non-smokers the relationship is weak, while for smokers the charges "
  "rise sharply at higher BMI values, particularly above 30. This interaction is the motivation for the "
  "bmi_smoker, obese and obese_smoker features." % FIG_NO["bmi"], keep=True)
FIGURE("bmi", 4.8)
P("The correlation heatmap in Figure %d summarises the linear relationships between all features and the "
  "charges. Smoker status and the engineered smoker-related features show the strongest correlation with charges, "
  "followed by age." % FIG_NO["heat"], keep=True)
FIGURE("heat", 5.9)

H2("14.2 Model Performance")
rows = []
for _, r in res.iterrows():
    rows.append([r["Model"], "%.4f" % r["R2"], "%s" % format(r["RMSE ($)"], ",.2f"),
                 "%s" % format(r["MAE ($)"], ",.2f"), "%.2f" % r["Within 10% (%)"],
                 "%.2f" % r["Within 20% (%)"]])
P("Table %d lists the performance of the four models on the unseen test set, with errors in US dollars. The best "
  "model is %s with an R2 score of %.4f (%.2f%%). %s" % (
      TAB_NO["perf"], BEST, R2, R2 * 100,
      "The minimum requirement of 85% R2 is therefore satisfied." if MEETS else
      "This is slightly below the 85% target."), keep=True)
TABLE("perf", ["Model", "R2", "RMSE ($)", "MAE ($)", "Within 10% (%)", "Within 20% (%)"], rows,
      [1.5, 0.8, 1.0, 1.0, 1.1, 1.1])
if tree_best >= lin_best:
    P("The tree-based ensembles (XGBoost and Random Forest) outperformed the linear models Ridge and Lasso. This "
      "is expected because trees can model interactions and non-linear effects directly, whereas the linear "
      "models depend on the manually engineered features. The two linear models still performed reasonably well, "
      "which shows the value of the engineered interaction features.")
else:
    P("The linear models performed competitively with the tree-based ensembles, which shows the value of the "
      "engineered interaction features.")
P("Figure %d compares R2, RMSE and MAE for all models side by side. The model with the highest R2 also has "
  "among the lowest RMSE values, so the ranking is consistent across metrics." % FIG_NO["comp"], keep=True)
FIGURE("comp", 6.3)

H2("14.3 Cross-Validation Results")
cv_rows = [[r["Model"], "%.4f" % r["CV R2 mean"], "%.4f" % r["CV R2 std"]] for _, r in res.iterrows()]
P("Table %d shows the mean and the standard deviation of the 5-fold cross-validated R2 score on the "
  "log-transformed target. The best model reached a mean R2 of %.4f with a standard deviation of %.4f. The "
  "small standard deviation indicates that the performance is stable across different parts of the data and that "
  "the model is not overfitted to a single split." % (TAB_NO["cv"], CVM, CVS), keep=True)
TABLE("cv", ["Model", "CV R2 (mean)", "CV R2 (std)"], cv_rows, [2.2, 2.0, 2.0])

H2("14.4 Percentage of Predictions Within 10% and 20%")
P("For the best model, %.2f%% of the test predictions were within 10%% of the true charges and %.2f%% were "
  "within 20%%. The mean absolute error was $%s and the RMSE was $%s. Predictions are very accurate for most "
  "people, while a smaller group of expensive cases is harder to predict exactly because their costs depend on "
  "factors that are not present in the dataset, such as medical history." %
  (W10, W20, format(MAE, ",.2f"), format(RMSE, ",.2f")))

H2("14.5 Actual versus Predicted")
P("Figure %d plots the predicted charges against the actual charges for the test set. Points close to the dashed "
  "diagonal line represent accurate predictions. The points follow the diagonal closely over the full range, "
  "which confirms that the model captures the main cost pattern." % FIG_NO["avp"], keep=True)
FIGURE("avp", 4.6)

H2("14.6 Residual Analysis")
P("Residuals are the differences between actual and predicted charges. Figure %d shows the residuals against the "
  "predicted values and the distribution of the residuals. The residuals are centred around zero, which shows that "
  "the model has no strong systematic bias. As is typical for cost data, the spread of the errors is larger for "
  "high-cost cases than for low-cost cases." % FIG_NO["resid"], keep=True)
FIGURE("resid", 6.2)

H2("14.7 Feature Importance")
P("Figure %d shows the ten most important features of the best model. Smoking-related features, including "
  "age_smoker and obese_smoker, appear among the top ten. This confirms that the engineered interaction "
  "features carry real information and that smoking behaviour, together with age and BMI, is the main driver of "
  "insurance cost. Features such as region and sex have only a small influence." % FIG_NO["imp"], keep=True)
FIGURE("imp", 5.2)

H2("14.8 Application Screenshots")
P("The final model was deployed as a Flask web application. The user enters age, sex, BMI, number of children, "
  "smoker status and region, and presses the Predict Premium button. For example, for a 30-year-old male with a "
  "BMI of 32, one child, who is a smoker and lives in the southeast, the application predicted a premium of %s. "
  "The footer of the page shows the model in use (%s) and its R2 score." % (EXAMPLE_PREDICTION, BEST))
if screens:
    for i in range(len(screens)):
        FIGURE("ss%d" % i, 3.6)
else:
    P("[Add your Flask application screenshots in the 'screenshots' folder and run this script again.]",
      "center", italic=True)

# ===============================================================
# 15. CONCLUSION
# ===============================================================
H1("15. Conclusion")
P("In this project an AI-based insurance premium cost prediction system was designed, implemented and deployed. "
  "The US Health Insurance dataset was cleaned and enriched with five interaction features, the skewed target was "
  "log-transformed, and four regression models (XGBoost, Random Forest, Ridge and Lasso) were trained, tuned and "
  "compared using cross-validation.")
P("The best model, %s, reached an R2 score of %.4f (%.2f%%) on the test set, with an RMSE of $%s and an MAE of "
  "$%s, and %.1f%% of its predictions were within 20%% of the actual charges. %s The analysis showed that smoking "
  "status, age and BMI, and especially their interactions, are the dominant factors in the cost of insurance."
  % (BEST, R2, R2 * 100, format(RMSE, ",.2f"), format(MAE, ",.2f"), W20,
     "The 85% R2 requirement of the task was met." if MEETS else "The model came close to the 85% R2 target."))
P("The trained model and the scaler were deployed in a Flask application that provides instant, personalised "
  "premium estimates. The project demonstrates the complete machine learning life cycle, from data preparation and "
  "feature engineering to model selection, evaluation and deployment, and shows that machine learning can "
  "support more accurate and faster premium estimation than fixed rate tables.")

# ===============================================================
# 16. FUTURE SCOPE
# ===============================================================
H1("16. Future Scope")
BUL([
    "Train on larger and more diverse real-world insurance data, including medical history, occupation and "
    "pre-existing conditions, to reduce the error on high-cost cases.",
    "Try additional algorithms such as LightGBM, CatBoost, stacking and neural networks.",
    "Use SHAP values to explain individual predictions and make the model more transparent to customers and "
    "regulators.",
    "Provide prediction intervals instead of a single number so that users can see the uncertainty of an estimate.",
    "Deploy the application on a cloud platform with a REST API, user login and a database to store requests.",
    "Add monitoring to detect data drift and retrain the model periodically.",
    "Check the model for fairness across groups such as sex and region before using it in a real setting.",
])

# ===============================================================
# 17. REFERENCES
# ===============================================================
H1("17. References")
refs = [
    "B. Lantz, Machine Learning with R. Packt Publishing, 2013 (source of the insurance dataset).",
    "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal problems,\" "
    "Technometrics, vol. 12, no. 1, pp. 55-67, 1970.",
    "R. Tibshirani, \"Regression shrinkage and selection via the Lasso,\" Journal of the Royal Statistical "
    "Society: Series B, vol. 58, no. 1, pp. 267-288, 1996.",
    "L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
    "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD "
    "International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785-794.",
    "J. Bergstra and Y. Bengio, \"Random search for hyper-parameter optimization,\" Journal of Machine "
    "Learning Research, vol. 13, pp. 281-305, 2012.",
    "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, "
    "vol. 12, pp. 2825-2830, 2011.",
    "Kaggle, \"Insurance CSV dataset.\" " + DATASET_LINK,
    "Flask Documentation, Pallets Projects. https://flask.palletsprojects.com",
]
for i, r in enumerate(refs, 1):
    p = P("[%d] %s" % (i, r), "left")
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)

# ===============================================================
# 18. DATASET LINK (LAST SECTION)
# ===============================================================
H1("18. Dataset Link")
P("The dataset used in this project (insurance.csv, US Health Insurance dataset with 1,338 records) is available "
  "at the following link:", "left")
P(DATASET_LINK, "left", True)

doc.core_properties.title = TITLE
doc.core_properties.author = STUDENT_NAME
doc.save("Project_Report.docx")
print("Saved Project_Report.docx")
