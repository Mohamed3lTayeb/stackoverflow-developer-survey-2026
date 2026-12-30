import asyncio
import io
import os
import sys
from difflib import get_close_matches

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from imblearn.combine import SMOTEENN
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Automated Data Analysis & Visualization Platform",
    page_icon="",
    layout="wide",
)



def save_snapshot():
    if "df_cleaned" in st.session_state and st.session_state["df_cleaned"] is not None:
        st.session_state.setdefault("history", []).append(
            st.session_state["df_cleaned"].copy()
        )
        if len(st.session_state["history"]) > 5:
            st.session_state["history"].pop(0)


def try_parse_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    extracted = series.astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce")


def is_potentially_numeric(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    return try_parse_numeric(non_null).notna().mean() >= 0.5


def auto_clean_unique_values(
    df: pd.DataFrame,
    similarity: float = 0.85,
    rare_ratio: float = 0.02,
    exclude_cols: list | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    logs: list[str] = []
    if exclude_cols is None:
        exclude_cols = []

    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in exclude_cols:
            continue
        cleaned = (
            df[col]
            .astype(str)
            .str.strip()
            .replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan})
        )
        converted = try_parse_numeric(cleaned)
        if cleaned.notna().sum() > 0 and (
            converted.notna().sum() / cleaned.notna().sum()
        ) >= 0.80:
            df[col] = converted
            logs.append(f"[Auto Type] Converted '{col}' to numeric.")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in exclude_cols:
            df[col] = df[col].apply(lambda x: str(x).strip() if pd.notna(x) else x)
            continue

        df[col] = df[col].apply(
            lambda x: str(x).strip().title() if pd.notna(x) else x
        )

        if df[col].nunique() > 30:
            continue

        value_counts = df[col].value_counts(normalize=True)
        common_vals = value_counts[value_counts >= rare_ratio].index.tolist()
        rare_vals = value_counts[value_counts < rare_ratio].index.tolist()

        fix_map = {}
        for rv in rare_vals:
            if any(ch.isdigit() for ch in str(rv)):
                continue
            match = get_close_matches(
                str(rv), [str(cv) for cv in common_vals], n=1, cutoff=similarity
            )
            if match:
                fix_map[rv] = match[0]
                logs.append(f"[Auto Fix] Column '{col}': '{rv}' -> '{match[0]}'")

        if fix_map:
            df[col] = df[col].replace(fix_map)

    return df, logs


def build_data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        missing_cnt = int(df[col].isna().sum())
        missing_pct = (missing_cnt / len(df) * 100) if len(df) > 0 else 0
        rows.append(
            {
                "Column": col,
                "Type": str(df[col].dtype),
                "Non-Null": int(df[col].notna().sum()),
                "Missing": missing_cnt,
                "Missing (%)": round(missing_pct, 2),
                "Unique Values": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def build_analysis_report_html(df: pd.DataFrame) -> str:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    quality_html = build_data_quality_report(df).to_html(index=False, border=1)
    desc_html = (
        df[num_cols].describe().T.round(2).to_html(border=1)
        if num_cols
        else "<p>No numerical columns available.</p>"
    )
    return f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>Automated Data Analysis Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 30px; color: #222; }}
            h1, h2 {{ color: #1f4e79; }}
            table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; font-size: 13px; }}
            th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
            th {{ background-color: #f0f4f8; }}
            .meta {{ background: #f8f9fa; padding: 12px; border-left: 4px solid #1f4e79; margin-bottom: 20px; }}
        </style>
    </head>
    <body>
        <h1>Automated Data Analysis Report</h1>
        <div class="meta">
            <p><strong>Rows:</strong> {df.shape[0]} &nbsp;|&nbsp; <strong>Columns:</strong> {df.shape[1]}</p>
            <p><strong>Total Missing Values:</strong> {int(df.isna().sum().sum())} &nbsp;|&nbsp; <strong>Duplicate Rows:</strong> {int(df.duplicated().sum())}</p>
            <p><strong>Numerical Columns ({len(num_cols)}):</strong> {", ".join(num_cols) if num_cols else "None"}</p>
            <p><strong>Categorical Columns ({len(cat_cols)}):</strong> {", ".join(cat_cols) if cat_cols else "None"}</p>
        </div>
        <h2>1. Data Quality Report</h2>
        {quality_html}
        <h2>2. Descriptive Statistics (Numerical Columns)</h2>
        {desc_html}
    </body>
    </html>
    """


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="cleaned_data")
    return output.getvalue()


st.session_state.setdefault("history", [])

st.sidebar.title(" Data Analysis Platform")
uploaded = st.sidebar.file_uploader("ارفع ملف البيانات (CSV / Excel)", type=["csv", "xlsx"])

if uploaded is not None:
    file_key = f"{uploaded.name}_{uploaded.size}"
    if st.session_state.get("current_source") != file_key:
        df_loaded = (
            pd.read_csv(uploaded, low_memory=False)
            if uploaded.name.endswith(".csv")
            else pd.read_excel(uploaded)
        )
        st.session_state["current_source"] = file_key
        st.session_state["raw_df"] = df_loaded.copy()
        st.session_state["df_cleaned"] = df_loaded.copy()
        st.session_state["history"] = []
    df_raw = st.session_state["raw_df"]
else:
    st.title(" Automated Data Analysis & Visualization Platform")
    st.info("ارفع ملف CSV أو Excel من القائمة الجانبية لبدء التحليل.")
    st.stop()

active_df = st.session_state.get("df_cleaned", df_raw)

page = st.sidebar.selectbox(
    "اختر الصفحة:",
    [
        "1. Dashboard",
        "2. Data Explorer",
        "3. Data Cleaning",
        "4. EDA",
        "5. Visualization",
        "6. Data Preprocessing",
        "7. Machine Learning",
        "8. Export & Download",
    ],
)

st.sidebar.divider()
u1, u2 = st.sidebar.columns(2)
with u1:
    if st.button("↩ Undo", disabled=len(st.session_state["history"]) == 0, use_container_width=True):
        st.session_state["df_cleaned"] = st.session_state["history"].pop()
        st.rerun()
with u2:
    if st.button(" Reset", use_container_width=True):
        save_snapshot()
        st.session_state["df_cleaned"] = st.session_state["raw_df"].copy()
        st.rerun()

if page == "1. Dashboard":
    st.title(" لوحة التحكم الرئيسية")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("عدد الصفوف", active_df.shape[0])
    c2.metric("عدد الأعمدة", active_df.shape[1])
    c3.metric("القيم المفقودة", int(active_df.isna().sum().sum()))
    c4.metric("الصفوف المكررة", int(active_df.duplicated().sum()))

    st.subheader("نظرة سريعة على البيانات")
    st.dataframe(active_df.head(15), use_container_width=True)

elif page == "2. Data Explorer":
    st.title(" استكشاف البيانات (Data Explorer)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الصفوف", active_df.shape[0])
    c2.metric("الأعمدة", active_df.shape[1])
    c3.metric("القيم المفقودة", int(active_df.isna().sum().sum()))
    c4.metric("الصفوف المكررة", int(active_df.duplicated().sum()))

    st.subheader("تصنيف الأعمدة (Numerical vs Categorical)")
    num_cols = active_df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = active_df.select_dtypes(exclude=np.number).columns.tolist()
    tc1, tc2 = st.columns(2)
    with tc1:
        st.info(f"**الأعمدة الرقمية ({len(num_cols)}):**\n" + (", ".join(num_cols) if num_cols else "لا يوجد"))
    with tc2:
        st.success(f"**الأعمدة النصية/الفئوية ({len(cat_cols)}):**\n" + (", ".join(cat_cols) if cat_cols else "لا يوجد"))

    st.subheader("معاينة البيانات")
    pc1, pc2 = st.columns([2, 1])
    view_opt = pc1.radio(
        "عرض:", ["Head (الأول)", "Tail (الأخير)", "Random Sample"], horizontal=True
    )
    n_rows = pc2.slider("عدد الصفوف:", 5, 50, 15)
    if "Head" in view_opt:
        st.dataframe(active_df.head(n_rows), use_container_width=True)
    elif "Tail" in view_opt:
        st.dataframe(active_df.tail(n_rows), use_container_width=True)
    else:
        st.dataframe(
            active_df.sample(min(n_rows, len(active_df)), random_state=42),
            use_container_width=True,
        )

    st.subheader("الإحصاءات الوصفية (Descriptive Statistics)")
    if num_cols:
        st.dataframe(active_df[num_cols].describe().T.round(2), use_container_width=True)
    else:
        st.info("لا توجد أعمدة رقمية لعرض الإحصاءات الوصفية.")

    st.subheader("Automatic Data Quality Report")
    st.dataframe(build_data_quality_report(active_df), use_container_width=True)

    with st.expander("عرض مخرجات `df.info()` الخام"):
        buf = io.StringIO()
        active_df.info(buf=buf)
        st.code(buf.getvalue(), language="text")

elif page == "3. Data Cleaning":
    st.title(" تنظيف البيانات (Data Cleaning)")
    df = active_df.copy()
    st.write(f"**شكل البيانات الحالي:** `{df.shape[0]}` صف × `{df.shape[1]}` عمود")

    qc1, qc2, qc3 = st.columns(3)
    with qc1:
        drop_cols = st.multiselect("حذف أعمدة غير مطلوبة:", df.columns.tolist())
        if st.button(" حذف الأعمدة المختارة", use_container_width=True) and drop_cols:
            save_snapshot()
            st.session_state["df_cleaned"] = df.drop(columns=drop_cols)
            st.rerun()
    with qc2:
        text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        conv_cols = st.multiselect("تحويل أعمدة نصية إلى رقمية:", text_cols)
        if st.button(" تحويل إلى رقمي", use_container_width=True) and conv_cols:
            save_snapshot()
            for col in conv_cols:
                df[col] = try_parse_numeric(df[col])
            st.session_state["df_cleaned"] = df
            st.rerun()
    with qc3:
        if st.button(" إزالة الصفوف المكررة", use_container_width=True):
            save_snapshot()
            deduped = df.drop_duplicates(keep="first")
            if "ResponseId" in deduped.columns:
                deduped = deduped.copy()
                deduped["ResponseId"] = deduped["ResponseId"].astype(str).str.strip().str.replace("_DUP", "", regex=False)
                deduped = deduped.drop_duplicates(subset=["ResponseId"], keep="first")
            st.session_state["df_cleaned"] = deduped
            st.rerun()
        if st.button(" حذف كل الصفوف التي بها NaN", use_container_width=True):
            save_snapshot()
            st.session_state["df_cleaned"] = df.dropna()
            st.rerun()
        if st.button(" Auto Clean Text Typos", use_container_width=True):
            save_snapshot()
            cleaned_df, logs = auto_clean_unique_values(df)
            st.session_state["df_cleaned"] = cleaned_df
            st.session_state["auto_clean_logs"] = logs
            st.rerun()

    if st.session_state.get("auto_clean_logs"):
        with st.expander("سجل التنظيف التلقائي الأخير"):
            for line in st.session_state["auto_clean_logs"]:
                st.write(line)

    st.divider()
    st.subheader(" معالجة القيم المفقودة (Handle Missing Values)")
    missing_cols = df.columns[df.isna().sum() > 0].tolist()
    if missing_cols:
        mc1, mc2, mc3 = st.columns(3)
        miss_col = mc1.selectbox("اختر العمود الذي يحتوي على NaN:", missing_cols)
        is_num = pd.api.types.is_numeric_dtype(df[miss_col])
        strategies = (
            ["Mean", "Median", "Mode", "Constant Value", "Drop Rows"]
            if is_num
            else ["Mode", "Constant Value", "Drop Rows"]
        )
        miss_strategy = mc2.selectbox("استراتيجية المعالجة:", strategies)
        const_val = ""
        if miss_strategy == "Constant Value":
            const_val = mc3.text_input("القيمة الثابتة:", value="0" if is_num else "Unknown")
        else:
            mc3.caption(f"عدد القيم المفقودة في `{miss_col}`: **{int(df[miss_col].isna().sum())}**")

        if st.button("تطبيق معالجة القيم المفقودة", use_container_width=True):
            save_snapshot()
            if miss_strategy == "Mean":
                df[miss_col] = df[miss_col].fillna(df[miss_col].mean())
            elif miss_strategy == "Median":
                df[miss_col] = df[miss_col].fillna(df[miss_col].median())
            elif miss_strategy == "Mode":
                mode_series = df[miss_col].mode()
                if not mode_series.empty:
                    df[miss_col] = df[miss_col].fillna(mode_series.iloc[0])
            elif miss_strategy == "Constant Value":
                val = float(const_val) if is_num and const_val.replace(".", "", 1).isdigit() else const_val
                df[miss_col] = df[miss_col].fillna(val)
            else:
                df = df.dropna(subset=[miss_col])
            st.session_state["df_cleaned"] = df
            st.rerun()
    else:
        st.success(" لا توجد أي قيم مفقودة (NaN) في البيانات الحالية.")

    st.divider()
    st.subheader(" كشف ومعالجة القيم الشاذة تلقائياً (Smart Outlier Detection)")
    num_cols_clean = df.select_dtypes(include=np.number).columns.tolist()
    if num_cols_clean:
        m1, m2 = st.columns(2)
        out_col = m1.selectbox("اختر عموداً رقمياً:", num_cols_clean)
        detect_method = m2.selectbox(
            "طريقة الاكتشاف التلقائي:",
            ["Smart Percentiles (1% - 99%)", "IQR (1.5 × IQR)", "Z-Score (±3 Std)"],
        )

        s = df[out_col].dropna()
        if detect_method == "Smart Percentiles (1% - 99%)":
            lower, upper = float(s.quantile(0.01)), float(s.quantile(0.99))
        elif detect_method == "IQR (1.5 × IQR)":
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        else:
            mean_val, std_val = float(s.mean()), float(s.std())
            lower, upper = mean_val - 3 * std_val, mean_val + 3 * std_val

        outliers_cnt = int(((df[out_col] < lower) | (df[out_col] > upper)).sum())
        st.caption(
            f"المدى المكتشف تلقائياً: `[{lower:.2f}, {upper:.2f}]` — عدد القيم الشاذة: **{outliers_cnt}**"
        )

        oc1, oc2 = st.columns([3, 1])
        out_action = oc1.selectbox(
            "الإجراء:",
            ["Replace with Median", "Clip to Bounds", "Replace with NaN"],
        )
        if oc2.button("تطبيق", key="fix_out_btn", use_container_width=True):
            save_snapshot()
            if out_action == "Clip to Bounds":
                df[out_col] = df[out_col].clip(lower=lower, upper=upper)
            elif out_action == "Replace with Median":
                df.loc[(df[out_col] < lower) | (df[out_col] > upper), out_col] = df[out_col].median()
            else:
                df.loc[(df[out_col] < lower) | (df[out_col] > upper), out_col] = np.nan
            st.session_state["df_cleaned"] = df
            st.rerun()

    st.divider()
    st.subheader(" استبدال قيمة معينة (Find & Replace)")
    target_col = st.selectbox("اختر عموداً:", df.columns)
    unique_vals = df[target_col].dropna().unique()
    st.caption(f"القيم الفريدة ({len(unique_vals)}): {list(unique_vals[:20])}")
    rc1, rc2, rc3 = st.columns([2, 2, 1])
    old_val = rc1.text_input("القيمة القديمة:", key="old_val")
    new_val = rc2.text_input("القيمة الجديدة:", key="new_val")
    if rc3.button("استبدال", use_container_width=True) and old_val != "":
        save_snapshot()
        df[target_col] = df[target_col].astype(str).replace(old_val, new_val)
        st.session_state["df_cleaned"] = df
        st.rerun()

    st.dataframe(active_df.head(30), use_container_width=True)

elif page == "4. EDA":
    st.title(" التحليل الإحصائي الاستكشافي (EDA)")
    df = active_df.copy()

    tab1, tab2, tab3 = st.tabs(["إحصاءات وصفية", "GroupBy ديناميكي", "مصفوفة الارتباط"])
    with tab1:
        num_df = df.select_dtypes(include=np.number)
        if not num_df.empty:
            st.dataframe(num_df.describe().T, use_container_width=True)
        cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        if cat_cols:
            selected_cat = st.selectbox("تكرارات عمود نصي (Value Counts):", cat_cols)
            st.dataframe(
                df[selected_cat].value_counts().reset_index(name="Count"),
                use_container_width=True,
            )

    with tab2:
        cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if cat_cols and num_cols:
            gc1, gc2, gc3 = st.columns(3)
            g_col = gc1.selectbox("تجميع حسب (Group By):", cat_cols)
            n_col = gc2.selectbox("العمود الرقمي:", num_cols)
            agg_fn = gc3.selectbox("العملية:", ["mean", "sum", "count", "median", "max", "min"])
            grouped = df.groupby(g_col)[n_col].agg(agg_fn).reset_index()
            st.dataframe(grouped, use_container_width=True)
        else:
            st.info("لا توجد أعمدة نصية ورقمية كافية لعمل GroupBy.")

    with tab3:
        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] >= 2:
            fig = px.imshow(
                num_df.corr(),
                text_auto=".2f",
                color_continuous_scale="Blues",
                title="Correlation Heatmap",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("محتاجين عمودين رقميين على الأقل لحساب الارتباط.")

elif page == "5. Visualization":
    st.title(" الرسوم البيانية التفاعلية (Dynamic Visualization)")
    df = active_df.copy()
    all_cols = df.columns.tolist()

    chart_type = st.selectbox(
        "اختر نوع الرسم:",
        [
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Bar Chart",
            "Pie Chart",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    if chart_type == "Correlation Heatmap":
        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] < 2:
            st.warning("محتاجين عمودين رقميين على الأقل لرسم Correlation Heatmap.")
            st.stop()
        fig = px.imshow(
            num_df.corr(),
            text_auto=".2f",
            color_continuous_scale="Blues",
            title="Correlation Heatmap",
        )
    else:
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("المحور X:", all_cols)
        y_col = c2.selectbox("المحور Y (اختياري):", ["بدون"] + all_cols)
        color_col = c3.selectbox("التلوين حسب (Color):", ["بدون"] + all_cols)

        color_arg = None if color_col == "بدون" else color_col
        y_arg = None if y_col == "بدون" else y_col

        if chart_type == "Histogram":
            fig = px.histogram(df, x=x_col, color=color_arg, title=f"Histogram of {x_col}")
        elif chart_type == "Box Plot":
            fig = px.box(df, x=x_col, y=y_arg, color=color_arg, title=f"Box Plot of {x_col}")
        elif chart_type == "Scatter Plot":
            if y_arg is None:
                st.warning("اختار محور Y لرسم Scatter Plot.")
                st.stop()
            fig = px.scatter(df, x=x_col, y=y_arg, color=color_arg, title=f"{x_col} vs {y_arg}")
        elif chart_type == "Bar Chart":
            fig = px.bar(df, x=x_col, y=y_arg, color=color_arg, title=f"Bar Chart of {x_col}")
        elif chart_type == "Line Chart":
            if y_arg is None:
                st.warning("اختار محور Y لرسم Line Chart.")
                st.stop()
            fig = px.line(df, x=x_col, y=y_arg, color=color_arg, title=f"Line Chart: {x_col} vs {y_arg}")
        else:
            fig = px.pie(df, names=x_col, title=f"Pie Chart of {x_col}", hole=0.35)

    st.plotly_chart(fig, use_container_width=True)
    chart_html = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button(
        "⬇ تحميل الرسمة التفاعلية (HTML)",
        data=chart_html,
        file_name=f"{chart_type.lower().replace(' ', '_')}.html",
        mime="text/html",
    )

elif page == "6. Data Preprocessing":
    st.title(" تجهيز البيانات للتعلم الآلي (Preprocessing)")
    df = active_df.copy()

    target_col = st.selectbox("اختر عمود الهدف (Target):", df.columns.tolist())
    feature_candidates = [c for c in df.columns if c != target_col]
    selected_features = st.multiselect(
        "اختر الأعمدة المدخلة (Features):", feature_candidates, default=feature_candidates
    )

    c1, c2, c3 = st.columns(3)
    enc_method = c1.selectbox("طريقة الترميز (Encoding):", ["One-Hot (drop_first=True)", "Label Encoding"])
    scale_method = c2.selectbox("طريقة القياس (Scaling):", ["StandardScaler", "MinMaxScaler", "بدون Scaling"])
    test_size = c3.slider("نسبة الاختبار (Test Size):", 0.1, 0.4, 0.2, 0.05)

    if st.button(" تطبيق التجهيز", type="primary"):
        if not selected_features:
            st.warning("اختار عمود واحد على الأقل في Features.")
            st.stop()

        work_df = df[selected_features + [target_col]].dropna()
        X = work_df[selected_features].copy()
        y = work_df[target_col].copy()

        cat_features = X.select_dtypes(exclude=np.number).columns.tolist()
        if enc_method == "One-Hot (drop_first=True)":
            X = pd.get_dummies(X, columns=cat_features, drop_first=True, dtype=int)
        else:
            for col in cat_features:
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10:
            problem_type = "Classification"
            if not pd.api.types.is_numeric_dtype(y):
                y = LabelEncoder().fit_transform(y.astype(str))
            y = np.asarray(y, dtype=int)
        else:
            problem_type = "Regression"
            y = np.asarray(y, dtype=float)

        strat = y if problem_type == "Classification" and len(np.unique(y)) > 1 and np.min(np.unique(y, return_counts=True)[1]) >= 2 else None
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=strat
        )

        scaler = None
        if scale_method == "StandardScaler":
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_test = scaler.transform(X_test_raw)
        elif scale_method == "MinMaxScaler":
            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_test = scaler.transform(X_test_raw)
        else:
            X_train = X_train_raw.values
            X_test = X_test_raw.values

        st.session_state["ml_data"] = {
            "X_train_raw": X_train_raw,
            "X_test_raw": X_test_raw,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": X.columns.tolist(),
            "target_col": target_col,
            "problem_type": problem_type,
            "scaler": scaler,
            "X_ref": X,
        }
        st.success(
            f"تم تجهيز البيانات بنجاح! نوع المشكلة: **{problem_type}** | "
            f"Train: `{X_train.shape[0]}` | Test: `{X_test.shape[0]}` | Features: `{X.shape[1]}`"
        )
        st.dataframe(X_train_raw.head(10), use_container_width=True)

elif page == "7. Machine Learning":
    st.title(" تدريب ومقارنة النماذج (ML + Ensemble + Live Prediction)")
    if "ml_data" not in st.session_state:
        st.warning("روح الأول لصفحة **`6. Data Preprocessing`** واضغط **تطبيق التجهيز**.")
        st.stop()

    ml_data = st.session_state["ml_data"]
    X_train, X_test = ml_data["X_train"], ml_data["X_test"]
    y_train, y_test = ml_data["y_train"], ml_data["y_test"]
    problem_type = ml_data["problem_type"]
    feature_names = ml_data["feature_names"]
    st.info(f"نوع المشكلة: **{problem_type}** | الهدف: **`{ml_data['target_col']}`**")

    cfg1, cfg2, cfg3 = st.columns(3)
    use_kbest = cfg1.checkbox("SelectKBest (Classification)", value=(problem_type == "Classification"))
    k_val = cfg2.slider("Top K Features:", 1, max(1, len(feature_names)), min(15, len(feature_names)))
    use_smoteenn = cfg3.checkbox("تطبيق SMOTEENN لموازنة الفئات (Train)", value=False)
    use_grid = st.checkbox("تفعيل GridSearchCV (cv=5) لضبط الـ Hyperparameters", value=False)

    if st.button(" تدريب ومقارنة جميع النماذج", type="primary", use_container_width=True):
        with st.spinner("جاري التدريب والمقارنة..."):
            k_best = None
            X_tr, X_te = X_train, X_test
            used_features = feature_names

            if problem_type == "Classification":
                et_sel = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                et_sel.fit(X_train, y_train)
                importances = pd.Series(et_sel.feature_importances_, index=feature_names).sort_values(ascending=False)
                st.session_state["ml_importances"] = importances

                if use_kbest and k_val < len(feature_names):
                    k_best = SelectKBest(score_func=f_classif, k=k_val)
                    X_tr = k_best.fit_transform(X_train, y_train)
                    X_te = k_best.transform(X_test)
                    used_features = [feature_names[i] for i in k_best.get_support(indices=True)]

                X_tr_fit, y_tr_fit = X_tr, y_train
                if use_smoteenn and len(np.unique(y_train)) > 1:
                    X_tr_fit, y_tr_fit = SMOTEENN(random_state=42).fit_resample(X_tr, y_train)

                models = {
                    "Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [0.1, 1, 10]}),
                    "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 7]}),
                    "Decision Tree": (DecisionTreeClassifier(random_state=42), {"max_depth": [5, 10, None]}),
                    "Random Forest (Ensemble)": (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), {"n_estimators": [50, 100]}),
                    "ExtraTrees (Ensemble)": (ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), {"n_estimators": [50, 100]}),
                    "Bagging (Ensemble)": (BaggingClassifier(random_state=42, n_jobs=-1), {"n_estimators": [20, 50]}),
                    "AdaBoost (Ensemble)": (AdaBoostClassifier(random_state=42), {"n_estimators": [50, 100]}),
                    "Gradient Boosting (Ensemble)": (GradientBoostingClassifier(random_state=42), {"n_estimators": [50, 100]}),
                    "XGBoost (Ensemble)": (XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1), {"n_estimators": [50, 100], "max_depth": [3, 6]}),
                }

                results = []
                trained_models = {}
                for name, (mdl, params) in models.items():
                    if use_grid:
                        gs = GridSearchCV(mdl, params, cv=5, scoring="accuracy", n_jobs=-1)
                        gs.fit(X_tr_fit, y_tr_fit)
                        best_m = gs.best_estimator_
                    else:
                        mdl.fit(X_tr_fit, y_tr_fit)
                        best_m = mdl
                    train_acc = accuracy_score(y_train, best_m.predict(X_tr)) * 100
                    preds = best_m.predict(X_te)
                    test_acc = accuracy_score(y_test, preds) * 100
                    f1 = f1_score(y_test, preds, average="weighted", zero_division=0) * 100
                    diff = round(train_acc - test_acc, 2)
                    fit_status = "Right Fit" if abs(diff) <= 5.0 else ("Overfitting" if diff > 5.0 else "Underfitting")
                    results.append({
                        "Model": name,
                        "Train Acc (%)": round(train_acc, 2),
                        "Test Acc (%)": round(test_acc, 2),
                        "F1 (%)": round(f1, 2),
                        "Diff": diff,
                        "Fit Status": fit_status,
                    })
                    trained_models[name] = best_m
                res_df = pd.DataFrame(results).sort_values("F1 (%)", ascending=False)
            else:
                models = {
                    "Linear Regression": (LinearRegression(), {}),
                    "Decision Tree": (DecisionTreeRegressor(random_state=42), {"max_depth": [5, 10, None]}),
                    "Random Forest (Ensemble)": (RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), {"n_estimators": [50, 100]}),
                    "Gradient Boosting (Ensemble)": (GradientBoostingRegressor(random_state=42), {"n_estimators": [50, 100]}),
                }
                results = []
                trained_models = {}
                for name, (mdl, params) in models.items():
                    if use_grid and params:
                        gs = GridSearchCV(mdl, params, cv=5, scoring="r2", n_jobs=-1)
                        gs.fit(X_tr, y_train)
                        best_m = gs.best_estimator_
                    else:
                        mdl.fit(X_tr, y_train)
                        best_m = mdl
                    train_r2 = r2_score(y_train, best_m.predict(X_tr))
                    preds = best_m.predict(X_te)
                    test_r2 = r2_score(y_test, preds)
                    diff = round(train_r2 - test_r2, 4)
                    fit_status = "Right Fit" if abs(diff) <= 0.10 else ("Overfitting" if diff > 0.10 else "Underfitting")
                    results.append({
                        "Model": name,
                        "Train R2": round(train_r2, 4),
                        "Test R2": round(test_r2, 4),
                        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                        "MAE": round(mean_absolute_error(y_test, preds), 4),
                        "Diff": diff,
                        "Fit Status": fit_status,
                    })
                    trained_models[name] = best_m
                res_df = pd.DataFrame(results).sort_values("Test R2", ascending=False)

            best_name = res_df.iloc[0]["Model"]
            best_model = trained_models[best_name]
            joblib.dump(best_model, "best_dynamic_model.joblib")

            st.session_state["ml_results"] = res_df
            st.session_state["best_model"] = best_model
            st.session_state["best_model_name"] = best_name
            st.session_state["ml_k_best"] = k_best
            st.session_state["ml_X_te"] = X_te
            st.session_state["ml_used_features"] = used_features

    if "ml_results" in st.session_state:
        st.success(f"أفضل موديل: **{st.session_state['best_model_name']}** (تم حفظه في `best_dynamic_model.joblib`)")
        st.dataframe(st.session_state["ml_results"], use_container_width=True)

        if problem_type == "Classification":
            c1, c2 = st.columns(2)
            with c1:
                if "ml_importances" in st.session_state:
                    imp_df = st.session_state["ml_importances"].head(12).reset_index()
                    imp_df.columns = ["Feature", "Importance"]
                    fig_imp = px.bar(
                        imp_df.sort_values("Importance"),
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        title="Top Feature Importances (ExtraTrees)",
                    )
                    st.plotly_chart(fig_imp, use_container_width=True)
            with c2:
                y_pred = st.session_state["best_model"].predict(st.session_state["ml_X_te"])
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix")
                st.plotly_chart(fig_cm, use_container_width=True)

            rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            st.dataframe(pd.DataFrame(rep).transpose().round(4), use_container_width=True)

        st.divider()
        st.subheader(" Live Interactive Prediction")
        X_ref = ml_data["X_ref"]
        row_idx = st.number_input("تحميل قيم صف رقم:", min_value=0, max_value=len(X_ref) - 1, value=0)
        sample_vals = X_ref.iloc[row_idx].to_dict()
        user_inputs = {}
        cols = st.columns(4)
        for i, col_name in enumerate(X_ref.columns):
            user_inputs[col_name] = cols[i % 4].number_input(
                col_name, value=float(sample_vals[col_name]), key=f"pred_{col_name}"
            )
        if st.button("توقع النتيجة", type="primary"):
            in_df = pd.DataFrame([user_inputs])[X_ref.columns]
            in_arr = ml_data["scaler"].transform(in_df) if ml_data["scaler"] is not None else in_df.values
            if st.session_state.get("ml_k_best") is not None:
                in_arr = st.session_state["ml_k_best"].transform(in_arr)
            pred = st.session_state["best_model"].predict(in_arr)[0]
            st.info(f"التوقع النهائي: **`{pred}`**")

elif page == "8. Export & Download":
    st.title("⬇ تصدير وتحميل الملفات والتقارير")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "⬇ تحميل البيانات النظيفة (CSV)",
            data=active_df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "⬇ تحميل البيانات النظيفة (Excel)",
            data=to_excel_bytes(active_df),
            file_name="cleaned_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            "⬇ تحميل تقرير التحليل (HTML)",
            data=build_analysis_report_html(active_df).encode("utf-8"),
            file_name="analysis_report.html",
            mime="text/html",
            use_container_width=True,
        )

    if "ml_results" in st.session_state:
        st.subheader("نتائج مقارنة النماذج")
        st.dataframe(st.session_state["ml_results"], use_container_width=True)
        st.download_button(
            "⬇ تحميل مقارنة النماذج (CSV)",
            data=st.session_state["ml_results"].to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
        )

    if os.path.exists("best_dynamic_model.joblib"):
        with open("best_dynamic_model.joblib", "rb") as f:
            st.download_button(
                "⬇ تحميل أفضل موديل (.joblib)",
                data=f.read(),
                file_name="best_dynamic_model.joblib",
                mime="application/octet-stream",
            )