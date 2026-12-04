"""Generate the Power BI project (PBIP: TMDL semantic model + PBIR report) for the Credora dashboard.

    python tools/build_powerbi.py                      # writes powerbi/Credora_Risk_Dashboard.pbip (+ folders)
    python tools/build_powerbi.py --data-folder "D:/x/outputs/powerbi/"

Open powerbi/Credora_Risk_Dashboard.pbip in Power BI Desktop, click Refresh, then File > Save as .pbix if needed.
The CSVs come from `python -m src.powerbi_export` (run automatically by run_pipeline.py).
Pages: 1 Executive Overview | 2 Risk Analysis | 3 High-Risk Watchlist | 4 Customer Drivers (drill-through)
       5 Model & Governance
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "outputs" / "powerbi"
OUT = ROOT / "powerbi"
NAME = "Credora_Risk_Dashboard"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition"
BASE_THEME = Path(__file__).resolve().parent / "powerbi_assets" / "CY24SU10.json"

NAVY, GREEN, AMBER, RED, GREY = "#1F4E79", "#2E9E5B", "#F2A93B", "#D64545", "#5B6770"
BAND_COLORS = {"Low Risk": GREEN, "Medium Risk": AMBER, "High Risk": RED}

TABLES = [
    "fact_applications",
    "dim_customer",
    "customer_drivers",
    "dim_date",
    "dim_risk_band",
    "model_comparison",
    "profit_sensitivity",
    "fairness_audit",
    "psi_monitoring",
    "feature_importance",
]
DATE_COLS = {"application_date", "decision_date", "date", "month_start"}
SORT_BY = {
    ("fact_applications", "risk_category"): "band_order",
    ("fact_applications", "credit_band"): "credit_band_order",
    ("fact_applications", "income_band"): "income_band_order",
    ("fact_applications", "score_bucket"): "score_bucket_start",
    ("dim_customer", "risk_category"): "band_order",
    ("dim_customer", "credit_band"): "credit_band_order",
    ("dim_customer", "income_band"): "income_band_order",
    ("dim_customer", "age_band"): "age_band_order",
    ("dim_risk_band", "risk_category"): "band_order",
    ("dim_date", "month_label"): "year_month",
    ("fairness_audit", "group"): "group_order",
}
HIDDEN = {"band_order", "credit_band_order", "income_band_order", "score_bucket_start", "age_band_order", "group_order"}

# ----------------------------------------------------------------------------------------------- DAX measures
MEASURES = {
    "fact_applications": [
        ("Total Applications", "COUNTROWS(fact_applications)", "#,0"),
        (
            "Approved Applications",
            'CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] = "Approved")',
            "#,0",
        ),
        (
            "Approval Rate",
            'DIVIDE(CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] = "Approved"), '
            'CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] <> "Under Review"))',
            "0.0%",
        ),
        ("Disbursed Loans", "SUM(fact_applications[disbursed_flag])", "#,0"),
        ("Disbursed Amount (Rs Cr)", "DIVIDE(SUM(fact_applications[disbursed_amount]), 10000000)", "#,0.0"),
        (
            "Default Rate",
            "DIVIDE(SUM(fact_applications[loan_default]), "
            "COUNTROWS(FILTER(fact_applications, NOT ISBLANK(fact_applications[loan_default]))))",
            "0.0%",
        ),
        ("Defaults", "SUM(fact_applications[loan_default])", "#,0"),
        ("Defaulted Amount (Rs Cr)", "DIVIDE(SUM(fact_applications[defaulted_amount]), 10000000)", "#,0.0"),
        ("Avg Risk Score", "AVERAGE(fact_applications[risk_score])", "0.0"),
        (
            "High Risk Applications",
            'CALCULATE(COUNTROWS(fact_applications), fact_applications[risk_category] = "High Risk")',
            "#,0",
        ),
        ("High Risk App Share", "DIVIDE([High Risk Applications], [Total Applications])", "0.0%"),
        ("Expected Loss Proxy (Rs Cr)", "DIVIDE(SUM(fact_applications[expected_loss_proxy]), 10000000)", "#,0.00"),
        (
            "Portfolio Default Rate",
            "CALCULATE([Default Rate], REMOVEFILTERS(fact_applications), REMOVEFILTERS(dim_date), "
            "REMOVEFILTERS(dim_risk_band), REMOVEFILTERS(dim_customer))",
            "0.0%",
        ),
        ("Default Rate Lift", "DIVIDE([Default Rate], [Portfolio Default Rate])", '0.00"x"'),
        ("Avg Loan Amount (Rs L)", "DIVIDE(AVERAGE(fact_applications[requested_amount]), 100000)", "#,0.0"),
    ],
    "feature_importance": [("AUC Drop", "SUM(feature_importance[perm_importance_auc_drop])", "0.0000")],
    "dim_customer": [
        ("Customers", "COUNTROWS(dim_customer)", "#,0"),
        (
            "High Risk Customers",
            'CALCULATE(COUNTROWS(dim_customer), dim_customer[risk_category] = "High Risk")',
            "#,0",
        ),
        ("High Risk Share", "DIVIDE([High Risk Customers], [Customers])", "0.0%"),
        ("Avg Customer Score", "AVERAGE(dim_customer[risk_score])", "0.0"),
        ("Selected Customer Score", "MAX(dim_customer[risk_score])", "0"),
        ("Selected Customer PD", "MAX(dim_customer[p_default])", "0.0%"),
        (
            "Selected Customer",
            "IF(HASONEVALUE(dim_customer[customer_id]), VALUES(dim_customer[customer_id]), " '"All customers")',
            None,
        ),
        (
            "Selected Customer Band",
            'IF(HASONEVALUE(dim_customer[customer_id]), VALUES(dim_customer[risk_category]), "-")',
            None,
        ),
        (
            "Selected Customer Action",
            'IF(HASONEVALUE(dim_customer[customer_id]), VALUES(dim_customer[recommended_action]), "-")',
            None,
        ),
    ],
}


PRETTY = {
    "p_default": "PD",
    "risk_score": "Risk score",
    "risk_category": "Risk band",
    "cv_roc_auc": "CV ROC-AUC",
    "test_roc_auc": "Test ROC-AUC",
    "temporal_test_roc_auc": "Out-of-time ROC-AUC",
    "test_pr_auc": "PR-AUC",
    "precision_tuned": "Precision",
    "recall_tuned": "Recall",
    "f1_tuned": "F1",
    "fpr_pct": "False-positive %",
    "fnr_pct": "False-negative %",
    "approval_rate_pct": "Approval %",
    "actual_default_pct": "Default %",
    "high_risk_flag_pct": "High-risk flag %",
    "debt_to_income_ratio": "DTI",
    "credit_utilization_ratio": "Utilisation",
    "psi": "PSI",
    "assumed_lgd": "Assumed LGD",
    "optimal_cutoff_units": "Optimal cut-off (score <=)",
    "max_profit_units": "Max profit (units)",
    "max_profit_cr": "Max profit (Rs Cr)",
    "driver_rank": "#",
    "driver_label": "Risk driver",
    "num_late_payments_30d": "Late payments 30d",
    "num_defaults_prior": "Prior defaults",
    "loan_default": "Defaulted",
    "customer_id": "Customer",
    "application_id": "Application",
    "month_label": "Month",
    "requested_amount": "Requested (Rs)",
    "annual_income": "Annual income (Rs)",
    "recommended_action": "Recommended action",
}
COL_FORMATS = {
    "p_default": "0.0%",
    "debt_to_income_ratio": "0.00",
    "credit_utilization_ratio": "0%",
    "requested_amount": "#,0",
    "approved_amount": "#,0",
    "annual_income": "#,0",
    "disbursed_amount": "#,0",
    "assumed_margin": "0%",
    "assumed_lgd": "0%",
    "baseline_mean": "#,0.00",
    "recent_mean": "#,0.00",
    "psi": "0.000",
    "max_profit_units": "#,0.0",
    "max_profit_cr": "#,0.00",
    "approval_rate_pct": "0.0",
    "actual_default_pct": "0.0",
    "high_risk_flag_pct": "0.0",
    "fpr_pct": "0.0",
    "fnr_pct": "0.0",
    "recall_pct": "0.0",
    "avg_score": "0.0",
    "loan_default": "0",
}
for _m in (
    "cv_roc_auc",
    "test_roc_auc",
    "test_pr_auc",
    "accuracy_tuned",
    "precision_tuned",
    "recall_tuned",
    "f1_tuned",
    "temporal_test_roc_auc",
    "temporal_test_pr_auc",
):
    COL_FORMATS[_m] = "0.000"


def pretty(prop: str) -> str:
    return PRETTY.get(prop, prop.replace("_", " ").capitalize())


def _id(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:20]


def tmdl_name(n: str) -> str:
    return n if n.replace("_", "").isalnum() and not n[0].isdigit() else "'" + n.replace("'", "''") + "'"


# ----------------------------------------------------------------------------------------------- semantic model
def column_types(df: pd.DataFrame):
    out = []
    for c, dt in df.dtypes.items():
        if c in DATE_COLS:
            out.append((c, "dateTime", "type date"))
        elif str(dt).startswith("int"):
            out.append((c, "int64", "Int64.Type"))
        elif str(dt).startswith("float"):
            out.append((c, "double", "type number"))
        else:
            out.append((c, "string", "type text"))
    return out


def table_tmdl(name: str, df: pd.DataFrame) -> str:
    cols = column_types(df)
    lines = [f"table {name}", ""]
    if name == "dim_date":
        lines.insert(1, "\tdataCategory: Time")
    for mname, expr, fmt in MEASURES.get(name, []):
        lines.append(f"\tmeasure {tmdl_name(mname)} = {expr}")
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines.append("")
    for c, tmdl_t, _ in cols:
        lines.append(f"\tcolumn {tmdl_name(c)}")
        lines.append(f"\t\tdataType: {tmdl_t}")
        if tmdl_t == "dateTime":
            lines.append("\t\tformatString: dd-mmm-yyyy")
        elif c in COL_FORMATS and tmdl_t != "string":
            lines.append(f"\t\tformatString: {COL_FORMATS[c]}")
        if name == "dim_date" and c == "date":
            lines.append("\t\tisKey")
        if c in HIDDEN:
            lines.append("\t\tisHidden")
        lines.append("\t\tsummarizeBy: none")
        if (name, c) in SORT_BY:
            lines.append(f"\t\tsortByColumn: {SORT_BY[(name, c)]}")
        lines.append(f"\t\tsourceColumn: {c}")
        lines.append("")
    m_types = ", ".join(f'{{"{c}", {m}}}' for c, _, m in cols)
    lines += [
        f"\tpartition {name} = m",
        "\t\tmode: import",
        "\t\tsource =",
        "\t\t\t\tlet",
        f'\t\t\t\t    Source = Csv.Document(File.Contents(DataFolder & "{name}.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
        "\t\t\t\t    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
        f'\t\t\t\t    Typed = Table.TransformColumnTypes(Promoted, {{{m_types}}}, "en-US")',
        "\t\t\t\tin",
        "\t\t\t\t    Typed",
        "",
    ]
    return "\n".join(lines) + "\n"


RELATIONSHIPS = [
    ("fact_applications", "customer_id", "dim_customer", "customer_id"),
    ("fact_applications", "application_date", "dim_date", "date"),
    ("fact_applications", "risk_category", "dim_risk_band", "risk_category"),
    ("customer_drivers", "customer_id", "dim_customer", "customer_id"),
]


def build_semantic_model(base: Path, data_folder: str, frames: dict):
    sm = base / f"{NAME}.SemanticModel"
    d = sm / "definition"
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (sm / "definition.pbism").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
                "version": "4.2",
                "settings": {},
            },
            indent=2,
        )
    )
    (d / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1601\n")
    model = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tdiscourageImplicitMeasures",
        "\tsourceQueryCulture: en-US",
        "\tdataAccessOptions",
        "\t\tlegacyRedirects",
        "\t\treturnErrorValuesAsNull",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
    ] + [f"ref table {t}" for t in TABLES]
    (d / "model.tmdl").write_text("\n".join(model) + "\n")
    folder = data_folder
    (d / "expressions.tmdl").write_text(
        f'expression DataFolder = "{folder}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
        "\tannotation PBI_ResultType = Text\n"
    )
    rel = []
    for f_t, f_c, t_t, t_c in RELATIONSHIPS:
        rel += [f"relationship {_id(f_t, f_c, t_t)}", f"\tfromColumn: {f_t}.{f_c}", f"\ttoColumn: {t_t}.{t_c}", ""]
    (d / "relationships.tmdl").write_text("\n".join(rel))
    for t in TABLES:
        (d / "tables" / f"{t}.tmdl").write_text(table_tmdl(t, frames[t]))


# ----------------------------------------------------------------------------------------------- report helpers
def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


def col(entity, prop):
    return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def meas(entity, prop):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def proj(field):
    kind = "Column" if "Column" in field else "Measure"
    f = field[kind]
    out = {
        "field": field,
        "queryRef": f"{f['Expression']['SourceRef']['Entity']}.{f['Property']}",
        "nativeQueryRef": f["Property"],
    }
    if kind == "Column":
        out["displayName"] = pretty(f["Property"])
    return out


def in_filter(entity, prop, values, how="User", name=None):
    return {
        "name": name or _id("flt", entity, prop, *values),
        "field": col(entity, prop),
        "type": "Categorical",
        "filter": {
            "Version": 2,
            "From": [{"Name": "t", "Entity": entity, "Type": 0}],
            "Where": [
                {
                    "Condition": {
                        "In": {
                            "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": prop}}],
                            "Values": [[{"Literal": {"Value": f"'{v}'"}}] for v in values],
                        }
                    }
                }
            ],
        },
        "howCreated": how,
    }


def title_objs(text, size=12):
    return {
        "title": [
            {
                "properties": {
                    "show": lit("true"),
                    "text": lit(f"'{text}'"),
                    "fontSize": lit(f"{size}D"),
                    "fontColor": {"solid": {"color": lit(f"'{NAVY}'")}},
                    "bold": lit("true"),
                }
            }
        ],
        "border": [
            {"properties": {"show": lit("true"), "color": {"solid": {"color": lit("'#D9DEE5'")}}, "radius": lit("6D")}}
        ],
        "background": [
            {"properties": {"show": lit("true"), "color": {"solid": {"color": lit("'#FFFFFF'")}}, "transparency": lit("0D")}}
        ],
        "dropShadow": [{"properties": {"show": lit("false")}}],
    }


def band_color_selectors(entity, prop):
    out = []
    for band, color in BAND_COLORS.items():
        out.append(
            {
                "properties": {"fill": {"solid": {"color": lit(f"'{color}'")}}},
                "selector": {
                    "data": [
                        {
                            "scopeId": {
                                "Comparison": {
                                    "ComparisonKind": 0,
                                    "Left": col(entity, prop),
                                    "Right": {"Literal": {"Value": f"'{band}'"}},
                                }
                            }
                        }
                    ]
                },
            }
        )
    return out


class Page:
    def __init__(self, key, display, ordinal):
        self.name = _id("page", key)
        self.display, self.ordinal = display, ordinal
        self.visuals, self.filters, self.binding = [], [], None
        self._n = 0  # stable visual ids: header subtitle does not shift the numbering

    def add(self, vtype, x, y, w, h, query=None, objects=None, vc_objects=None, filters=None, sort=None, key=None):
        z = len(self.visuals) * 1000
        idx = self._n
        if key != "hdr_sub":
            self._n += 1
        visual = {"visualType": vtype, "drillFilterOtherVisuals": True}
        if query:
            q = {"queryState": {role: {"projections": [proj(f) for f in fields]} for role, fields in query.items()}}
            if sort:
                field, direction = sort
                q["sortDefinition"] = {"sort": [{"field": field, "direction": direction}], "isDefaultSort": False}
            visual["query"] = q
        if objects:
            visual["objects"] = objects
        if vc_objects:
            visual["visualContainerObjects"] = vc_objects
        v = {
            "$schema": f"{SCHEMA}/visualContainer/2.0.0/schema.json",
            "name": _id(self.name, key or idx),
            "position": {"x": x, "y": y, "z": z, "width": w, "height": h, "tabOrder": z},
            "visual": visual,
        }
        if filters:
            v["filterConfig"] = {"filters": filters}
        self.visuals.append(v)
        return v

    # convenience builders ------------------------------------------------------------------------------
    def textbox(self, x, y, w, h, runs, key=None):
        paragraphs = [
            {
                "textRuns": [
                    {"value": t, "textStyle": {"fontSize": f"{s}pt", "fontWeight": "bold" if b else "normal", "color": c}}
                ]
            }
            for t, s, b, c in runs
        ]
        return self.add("textbox", x, y, w, h, objects={"general": [{"properties": {"paragraphs": paragraphs}}]}, key=key)

    def card(self, x, y, w, h, field, label, font=22):
        return self.add(
            "card",
            x,
            y,
            w,
            h,
            query={"Values": [field]},
            objects={
                "labels": [{"properties": {"color": {"solid": {"color": lit(f"'{NAVY}'")}}, "fontSize": lit(f"{font}D")}}],
                "categoryLabels": [{"properties": {"show": lit("false")}}],
            },
            vc_objects=title_objs(label, 10),
        )

    def slicer(self, x, y, w, h, field, label, dropdown=True):
        objs = {"header": [{"properties": {"show": lit("true"), "text": lit(f"'{label}'")}}]}
        if dropdown:
            objs["data"] = [{"properties": {"mode": lit("'Dropdown'")}}]
        return self.add("slicer", x, y, w, h, query={"Values": [field]}, objects=objs)

    def chart(self, vtype, x, y, w, h, cat, ys, title, series=None, band_series=None, sort=None, extra_objects=None):
        q = {"Category": [cat], "Y": ys}
        if series is not None:
            q["Series"] = [series]
        objs = {
            "labels": [{"properties": {"show": lit("true"), "fontSize": lit("8D")}}],
            "legend": [{"properties": {"show": lit("true" if series is not None else "false"), "position": lit("'Top'")}}],
        }
        if vtype != "donutChart":
            objs["categoryAxis"] = [{"properties": {"showAxisTitle": lit("false")}}]
            objs["valueAxis"] = [{"properties": {"showAxisTitle": lit("false")}}]
        if band_series:
            objs["dataPoint"] = band_color_selectors(*band_series)
        elif series is None and vtype not in ("donutChart",):
            objs["dataPoint"] = [{"properties": {"fill": {"solid": {"color": lit(f"'{NAVY}'")}}}}]
        if extra_objects:
            objs.update(extra_objects)
        return self.add(vtype, x, y, w, h, query=q, objects=objs, vc_objects=title_objs(title), sort=sort)

    def table(self, x, y, w, h, fields, title, filters=None, sort=None, vtype="tableEx"):
        return self.add(
            vtype,
            x,
            y,
            w,
            h,
            query={"Values": fields},
            objects={"grid": [{"properties": {"textSize": lit("9D")}}]},
            vc_objects=title_objs(title),
            filters=filters,
            sort=sort,
        )

    def header(self, title, subtitle):
        self.add(
            "shape",
            0,
            0,
            1280,
            64,
            objects={
                "shape": [{"properties": {"tileShape": lit("'rectangle'")}}],
                "fill": [{"properties": {"fillColor": {"solid": {"color": lit(f"'{NAVY}'")}}, "transparency": lit("0D")}}],
                "outline": [{"properties": {"show": lit("false")}}],
            },
            key="hdr_bg",
        )
        t1 = self.textbox(12, 0, 660, 42, [(title, 15, True, "#FFFFFF")], key="hdr_txt")
        t2 = self.textbox(12, 34, 660, 30, [(subtitle, 9, False, "#DCE6F2")], key="hdr_sub")
        for t in (t1, t2):
            t["visual"]["visualContainerObjects"] = {"background": [{"properties": {"show": lit("false")}}]}

    def write(self, pages_dir: Path):
        pdir = pages_dir / self.name
        (pdir / "visuals").mkdir(parents=True, exist_ok=True)
        page = {
            "$schema": f"{SCHEMA}/page/1.4.0/schema.json",
            "name": self.name,
            "displayName": self.display,
            "displayOption": "FitToPage",
            "height": 720,
            "width": 1280,
            "objects": {
                "background": [{"properties": {"color": {"solid": {"color": lit("'#F3F6FA'")}}, "transparency": lit("0D")}}]
            },
        }
        if self.filters:
            page["filterConfig"] = {"filters": self.filters}
        if self.binding:
            page["pageBinding"] = self.binding
        (pdir / "page.json").write_text(json.dumps(page, indent=2))
        for v in self.visuals:
            vd = pdir / "visuals" / v["name"]
            vd.mkdir(exist_ok=True)
            (vd / "visual.json").write_text(json.dumps(v, indent=2))


# ----------------------------------------------------------------------------------------------- pages
def build_pages():
    FA, DC, DD = "fact_applications", "dim_customer", "dim_date"
    pages = []

    # ---------------- Page 1: Executive overview
    p = Page("exec", "1. Executive Overview", 1)
    p.header(
        "Credora Finance | Credit Risk Executive Overview",
        "Applications Jul 2022 - Jun 2024 | scores advise underwriters, never auto-reject",
    )
    p.slicer(1000, 3, 130, 58, col(FA, "loan_type"), "Loan type")
    p.slicer(1140, 3, 130, 58, col(DD, "year"), "Year")
    kpis = [
        ("Total Applications", "Applications"),
        ("Approval Rate", "Approval rate"),
        ("Disbursed Loans", "Disbursed loans"),
        ("Disbursed Amount (Rs Cr)", "Disbursed (Rs Cr)"),
        ("Default Rate", "Default rate"),
        ("Avg Risk Score", "Avg risk score"),
    ]
    for i, (m, label) in enumerate(kpis):
        p.card(16 + i * 210, 76, 198, 92, meas(FA, m), label)
    p.chart(
        "lineChart",
        16,
        180,
        620,
        260,
        col(DD, "month_label"),
        [meas(FA, "Approval Rate"), meas(FA, "Default Rate")],
        "Approval rate and default rate by month",
        sort=(col(DD, "month_label"), "Ascending"),
        extra_objects={
            "legend": [{"properties": {"show": lit("true"), "position": lit("'Top'")}}],
            "labels": [{"properties": {"show": lit("false")}}],
        },
    )
    p.chart(
        "clusteredColumnChart",
        648,
        180,
        616,
        260,
        col(FA, "loan_type"),
        [meas(FA, "Default Rate")],
        "Default rate by loan type (disbursed loans)",
        sort=(meas(FA, "Default Rate"), "Descending"),
    )
    p.chart(
        "donutChart",
        16,
        452,
        400,
        256,
        col(FA, "risk_category"),
        [meas(FA, "Total Applications")],
        "Applications by risk band",
        band_series=(FA, "risk_category"),
        extra_objects={"legend": [{"properties": {"show": lit("true"), "position": lit("'Right'")}}]},
    )
    p.chart(
        "clusteredBarChart",
        428,
        452,
        420,
        256,
        col(FA, "credit_band"),
        [meas(FA, "Default Rate")],
        "Default rate by bureau credit band",
        sort=(col(FA, "credit_band"), "Ascending"),
    )
    p.chart(
        "clusteredColumnChart",
        860,
        452,
        404,
        256,
        col(FA, "approval_status"),
        [meas(FA, "Total Applications")],
        "Applications by decision status",
        sort=(meas(FA, "Total Applications"), "Descending"),
    )
    pages.append(p)

    # ---------------- Page 2: Risk analysis
    p = Page("risk", "2. Risk Analysis", 2)
    p.header("Risk Analysis", "Score distribution, band performance and geography | use the slicers to segment")
    p.slicer(700, 3, 140, 58, col(FA, "loan_type"), "Loan type")
    p.slicer(850, 3, 140, 58, col(DD, "month_label"), "Month")
    p.slicer(1000, 3, 140, 58, col(FA, "credit_band"), "Credit band")
    p.slicer(1150, 3, 120, 58, col(FA, "risk_category"), "Risk band")
    p.chart(
        "columnChart",
        16,
        76,
        620,
        300,
        col(FA, "score_bucket"),
        [meas(FA, "Total Applications")],
        "Risk score distribution (0-100), coloured by band",
        series=col(FA, "risk_category"),
        band_series=(FA, "risk_category"),
        sort=(col(FA, "score_bucket"), "Ascending"),
    )
    p.table(
        648,
        76,
        616,
        176,
        [
            col("dim_risk_band", "risk_category"),
            col("dim_risk_band", "score_range"),
            meas(FA, "Total Applications"),
            meas(FA, "Disbursed Loans"),
            meas(FA, "Default Rate"),
            meas(FA, "Default Rate Lift"),
            meas(FA, "Avg Risk Score"),
        ],
        "Band performance (observed default on disbursed loans)",
        sort=(col("dim_risk_band", "risk_category"), "Ascending"),
    )
    p.chart(
        "lineChart",
        648,
        262,
        616,
        114,
        col(DD, "month_label"),
        [meas(FA, "Avg Risk Score")],
        "Average risk score by month",
        sort=(col(DD, "month_label"), "Ascending"),
        extra_objects={"labels": [{"properties": {"show": lit("false")}}]},
    )
    p.chart(
        "barChart",
        16,
        388,
        620,
        320,
        col(FA, "state"),
        [meas(FA, "Total Applications")],
        "Risk band mix by state",
        series=col(FA, "risk_category"),
        band_series=(FA, "risk_category"),
        sort=(meas(FA, "Total Applications"), "Descending"),
        extra_objects={"labels": [{"properties": {"show": lit("false")}}]},
    )
    p.chart(
        "clusteredColumnChart",
        648,
        388,
        300,
        320,
        col(FA, "income_band"),
        [meas(FA, "Default Rate")],
        "Default rate by annual income",
        sort=(col(FA, "income_band"), "Ascending"),
    )
    p.chart(
        "clusteredColumnChart",
        960,
        388,
        304,
        320,
        col(FA, "employment_type"),
        [meas(FA, "Default Rate")],
        "Default rate by employment",
        sort=(meas(FA, "Default Rate"), "Descending"),
    )
    pages.append(p)

    # ---------------- Page 3: Watchlist
    p = Page("watch", "3. High-Risk Watchlist", 3)
    p.header("High-Risk Watchlist", "Customers in the High band | right-click a row > Drill through > Customer Drivers")
    p.slicer(1000, 3, 130, 58, col(DC, "state"), "State")
    p.slicer(1140, 3, 130, 58, col(DC, "employment_type"), "Employment")
    p.card(16, 76, 240, 92, meas(DC, "High Risk Customers"), "High-risk customers")
    p.card(268, 76, 240, 92, meas(DC, "High Risk Share"), "High-risk share")
    p.card(520, 76, 240, 92, meas(DC, "Avg Customer Score"), "Avg customer score")
    p.card(772, 76, 240, 92, meas(DC, "Customers"), "Customers scored")
    p.chart(
        "clusteredBarChart",
        1024,
        76,
        240,
        632,
        col(DC, "state"),
        [meas(DC, "High Risk Customers")],
        "High-risk customers by state",
        sort=(meas(DC, "High Risk Customers"), "Descending"),
        extra_objects={"dataPoint": [{"properties": {"fill": {"solid": {"color": lit(f"'{RED}'")}}}}]},
    )
    p.table(
        16,
        180,
        996,
        528,
        [
            col(DC, "customer_id"),
            col(DC, "risk_score"),
            col(DC, "p_default"),
            col(DC, "state"),
            col(DC, "employment_type"),
            col(DC, "credit_score"),
            col(DC, "debt_to_income_ratio"),
            col(DC, "credit_utilization_ratio"),
            col(DC, "loan_type"),
            col(DC, "recommended_action"),
        ],
        "High-risk customers ranked by score",
        filters=[in_filter(DC, "risk_category", ["High Risk"])],
        sort=(col(DC, "risk_score"), "Descending"),
    )
    pages.append(p)

    # ---------------- Page 4: Drill-through - customer drivers
    p = Page("drill", "4. Customer Drivers", 4)
    flt = in_filter(DC, "customer_id", [], how="Drillthrough", name="DrillCustomer")
    flt.pop("filter")
    p.filters = [flt]
    p.binding = {
        "name": _id("binding", "customer"),
        "type": "Drillthrough",
        "parameters": [{"name": "Param_DrillCustomer", "boundFilter": "DrillCustomer", "fieldExpr": col(DC, "customer_id")}],
    }
    p.header(
        "Customer Drivers (drill-through)",
        "Why this customer scored as they did | top reason codes from the logistic scorecard",
    )
    p.card(16, 76, 300, 92, meas(DC, "Selected Customer"), "Customer", font=18)
    p.card(328, 76, 200, 92, meas(DC, "Selected Customer Score"), "Risk score (0-100)")
    p.card(540, 76, 200, 92, meas(DC, "Selected Customer PD"), "Probability of default")
    p.card(752, 76, 220, 92, meas(DC, "Selected Customer Band"), "Risk band", font=18)
    p.card(984, 76, 280, 92, meas(DC, "Selected Customer Action"), "Recommended action", font=12)
    p.table(
        16,
        180,
        500,
        250,
        [col("customer_drivers", "driver_rank"), col("customer_drivers", "driver_label")],
        "Top risk drivers (largest positive contributions)",
        sort=(col("customer_drivers", "driver_rank"), "Ascending"),
    )
    p.table(
        528,
        180,
        736,
        250,
        [
            col(DC, "credit_score"),
            col(DC, "credit_band"),
            col(DC, "credit_utilization_ratio"),
            col(DC, "debt_to_income_ratio"),
            col(DC, "num_late_payments_30d"),
            col(DC, "num_defaults_prior"),
            col(DC, "annual_income"),
            col(DC, "employment_type"),
            col(DC, "score_basis"),
        ],
        "Customer credit profile (no contact PII)",
    )
    p.table(
        16,
        442,
        1248,
        266,
        [
            col(FA, "application_id"),
            col(FA, "application_date"),
            col(FA, "loan_type"),
            col(FA, "requested_amount"),
            col(FA, "approval_status"),
            col(FA, "risk_score"),
            col(FA, "risk_category"),
            col(FA, "loan_default"),
        ],
        "Application history for this customer",
        sort=(col(FA, "application_date"), "Descending"),
    )
    pages.append(p)

    # ---------------- Page 5: Model & governance
    MC, FAIR, PS, PSI = "model_comparison", "fairness_audit", "profit_sensitivity", "psi_monitoring"
    p = Page("gov", "5. Model & Governance", 5)
    p.header(
        "Model Performance & Responsible Lending",
        "Grouped + out-of-time validation | fairness audit | profit sensitivity (assumed economics) | PSI",
    )
    p.table(
        16,
        76,
        760,
        180,
        [
            col(MC, "model"),
            col(MC, "cv_roc_auc"),
            col(MC, "test_roc_auc"),
            col(MC, "temporal_test_roc_auc"),
            col(MC, "test_pr_auc"),
            col(MC, "precision_tuned"),
            col(MC, "recall_tuned"),
            col(MC, "f1_tuned"),
            col(MC, "champion"),
        ],
        "Model comparison (champion = best CV ROC-AUC)",
        sort=(col(MC, "cv_roc_auc"), "Descending"),
    )
    p.chart(
        "clusteredBarChart",
        788,
        76,
        476,
        296,
        col("feature_importance", "feature"),
        [meas("feature_importance", "AUC Drop")],
        "Top drivers: permutation importance (AUC drop)",
        sort=(meas("feature_importance", "AUC Drop"), "Descending"),
    )
    p.table(
        16,
        268,
        760,
        220,
        [
            col(FAIR, "dimension"),
            col(FAIR, "group"),
            col(FAIR, "approval_rate_pct"),
            col(FAIR, "actual_default_pct"),
            col(FAIR, "high_risk_flag_pct"),
            col(FAIR, "fpr_pct"),
            col(FAIR, "fnr_pct"),
        ],
        "Fairness audit: approval and error rates (%) by gender and age band",
        sort=(col(FAIR, "group"), "Ascending"),
    )
    p.table(
        16,
        500,
        620,
        208,
        [
            col(PS, "assumed_margin"),
            col(PS, "assumed_lgd"),
            col(PS, "optimal_cutoff_units"),
            col(PS, "max_profit_units"),
            col(PS, "max_profit_cr"),
        ],
        "Profit-optimal score cut-off under ASSUMED margin / LGD (not facts)",
    )
    p.table(
        648,
        384,
        616,
        324,
        [col(PSI, "feature"), col(PSI, "baseline_mean"), col(PSI, "recent_mean"), col(PSI, "psi"), col(PSI, "status")],
        "Monitoring design (simulated): PSI Jul22-Dec23 vs Jan-Jun24",
        sort=(col(PSI, "psi"), "Descending"),
    )
    pages.append(p)
    return pages


def build_report(base: Path):
    rep = base / f"{NAME}.Report"
    d = rep / "definition"
    if rep.exists():
        shutil.rmtree(rep)
    (d / "pages").mkdir(parents=True)
    (rep / "definition.pbir").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/1.0.0/schema.json",
                "version": "4.0",
                "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
            },
            indent=2,
        )
    )
    (d / "version.json").write_text(
        json.dumps({"$schema": f"{SCHEMA}/versionMetadata/1.0.0/schema.json", "version": "2.0.0"}, indent=2)
    )
    theme = {
        "name": "Credora",
        "dataColors": [NAVY, GREEN, AMBER, RED, "#4A90C2", "#8E6BBF", GREY, "#2BB3A3"],
        "good": GREEN,
        "neutral": AMBER,
        "bad": RED,
        "background": "#FFFFFF",
        "foreground": "#1B1B1B",
        "tableAccent": NAVY,
        "textClasses": {
            "title": {"fontFace": "Segoe UI Semibold", "color": NAVY, "fontSize": 12},
            "label": {"fontFace": "Segoe UI", "color": "#3A3A3A", "fontSize": 9},
            "callout": {"fontFace": "Segoe UI Semibold", "color": NAVY, "fontSize": 22},
        },
    }
    sr = rep / "StaticResources"
    (sr / "SharedResources" / "BaseThemes").mkdir(parents=True)
    (sr / "RegisteredResources").mkdir(parents=True)
    shutil.copy(BASE_THEME, sr / "SharedResources" / "BaseThemes" / "CY24SU10.json")
    (sr / "RegisteredResources" / "Credora.json").write_text(json.dumps(theme, indent=2))
    report = {
        "$schema": f"{SCHEMA}/report/1.3.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "reportVersionAtImport": "5.61", "type": "SharedResources"},
            "customTheme": {"name": "Credora.json", "reportVersionAtImport": "5.61", "type": "RegisteredResources"},
        },
        "layoutOptimization": "None",
        "resourcePackages": [
            {
                "name": "SharedResources",
                "type": "SharedResources",
                "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}],
            },
            {
                "name": "RegisteredResources",
                "type": "RegisteredResources",
                "items": [{"name": "Credora.json", "path": "Credora.json", "type": "CustomTheme"}],
            },
        ],
        "settings": {
            "useStylableVisualContainerHeader": True,
            "exportDataMode": "AllowSummarized",
            "defaultDrillFilterOtherVisuals": True,
            "allowChangeFilterTypes": True,
            "useEnhancedTooltips": True,
        },
    }
    (d / "report.json").write_text(json.dumps(report, indent=2))
    pages = build_pages()
    for p in pages:
        p.write(d / "pages")
    (d / "pages" / "pages.json").write_text(
        json.dumps(
            {
                "$schema": f"{SCHEMA}/pagesMetadata/1.0.0/schema.json",
                "pageOrder": [p.name for p in pages],
                "activePageName": pages[0].name,
            },
            indent=2,
        )
    )
    return pages


def main(data_folder: str):
    if not data_folder.endswith(("\\", "/")):
        data_folder += "\\"
    frames = {t: pd.read_csv(CSV_DIR / f"{t}.csv") for t in TABLES}
    OUT.mkdir(exist_ok=True)
    sm = OUT / f"{NAME}.SemanticModel"
    if sm.exists():
        shutil.rmtree(sm)
    build_semantic_model(OUT, data_folder, frames)
    pages = build_report(OUT)
    (OUT / f"{NAME}.pbip").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
                "version": "1.0",
                "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
                "settings": {"enableAutoRecovery": True},
            },
            indent=2,
        )
    )
    print(
        f"Power BI project -> {OUT / (NAME + '.pbip')}  ({len(pages)} pages, {sum(len(p.visuals) for p in pages)} visuals)"
    )
    print(f"DataFolder parameter = {data_folder}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default=r"C:\Users\lokes\Desktop\credora-platform\outputs\powerbi" + "\\")
    main(ap.parse_args().data_folder)
