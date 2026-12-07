"""Streamlit frontend. Talks to the FastAPI service via REST only."""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from api_client import ApiClient, ApiError

st.set_page_config(page_title="Book Price Studio", page_icon="📚", layout="wide")
st.session_state.setdefault("call_log", [])
st.session_state.setdefault("api_url", os.getenv("API_URL", "http://localhost:8000"))
client = ApiClient(st.session_state.api_url, log=st.session_state.call_log)


def safe(fn, *a, **kw):
    """Call the API; show a friendly error instead of a traceback."""
    try:
        return fn(*a, **kw)
    except ApiError as exc:
        st.error(str(exc))
        return None


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📚 Book Price Studio")
    st.caption("Крамар А.О., ФЕІ-46с")
    st.session_state.api_url = st.text_input("API URL", st.session_state.api_url)
    h = safe(client.health)
    if h:
        st.success(f"API online · model: {h['active_model'] or 'not trained'}")

    @st.fragment(run_every=5)
    def resources():
        try:
            r = client.resources()
            st.progress(int(r["cpu_pct"]), text=f"CPU {r['cpu_pct']:.0f}%")
            st.progress(int(r["ram_pct"]), text=f"RAM {r['ram_pct']:.0f}% ({r['ram_used_gb']} GB)")
            g = r["gpu"]
            st.progress(int(g["utilization_pct"]), text=f"GPU {g['utilization_pct']:.0f}%") if g else st.caption("GPU: not detected")
        except ApiError:
            st.caption("Resource usage unavailable")
    st.subheader("Server resources")
    resources()

if not h:
    st.stop()
schema = safe(client.schema)
if not schema:
    st.stop()
defaults, cats, nums, flags = schema["defaults"], schema["categorical"], schema["numeric"], schema["binary"]
FEATURES = schema["features"]

tab_train, tab_pred, tab_an, tab_log = st.tabs(["🛠 Training", "🔮 Prediction", "📊 Analytics", "🧾 API logs"])

# ---------------- training ----------------
with tab_train:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Dataset")
        rows = st.number_input("Rows to generate", 500, 100000, 20000, 500)
        if st.button("Generate dataset"):
            with st.spinner("Generating..."):
                if safe(client.generate_data, rows):
                    st.success("Dataset generated")
                    st.rerun()
        st.caption(f"Current dataset: {schema['rows']:,} rows, {len(FEATURES)} features")
        st.subheader("Model settings")
        algos = safe(client.models)["algorithms"]
        model_name = st.selectbox("Algorithm", list(algos))
        train_features = st.multiselect("Training features", FEATURES, default=FEATURES, key="train_feats")
        test_size = st.slider("Test size", 0.05, 0.45, 0.2, 0.05)
        seed = st.number_input("random_state", 0, 9999, 42)
        params = {}
        for k, v in algos[model_name].items():
            key = f"{model_name}_{k}"
            if isinstance(v, float):
                params[k] = st.number_input(k, 0.001, 1.0, v, 0.01, key=key, format="%.3f")
            else:
                val = st.number_input(k + (" (0 = unlimited)" if v is None else ""), 0, 2000, int(v or 0), key=key)
                params[k] = val if val else None
        go_train = st.button("Train Model", type="primary", disabled=not train_features)
    with c2:
        if go_train:
            with st.spinner(f"Training {model_name} via API..."):
                res = safe(client.train, {"model_name": model_name, "features": train_features, "test_size": test_size,
                                          "random_state": int(seed), "params": {k: v for k, v in params.items() if v is not None}})
            if res:
                st.session_state.train_result = res
                st.rerun()
        res = st.session_state.get("train_result")
        if res:
            st.subheader(f"Results · {res['model_name']} · {res['train_seconds']}s")
            m = res["metrics"]
            a, b, c, d = st.columns(4)
            a.metric("MAE", f"{m['mae']:.2f}"); b.metric("RMSE", f"{m['rmse']:.2f}")
            c.metric("R²", f"{m['r2']:.3f}"); d.metric("MAPE", f"{m['mape']:.1f}%")
            avp = pd.DataFrame(res["actual_vs_predicted"])
            fig = px.scatter(avp, x="actual", y="predicted", opacity=0.4, title="Actual vs Predicted")
            mx = float(avp.max().max())
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", name="ideal"))
            st.plotly_chart(fig, use_container_width=True)
            avp["residual"] = avp.actual - avp.predicted
            st.plotly_chart(px.histogram(avp, x="residual", nbins=60, title="Residuals"), use_container_width=True)
            fi = pd.DataFrame(res["feature_importance"]).head(20)
            st.plotly_chart(px.bar(fi.iloc[::-1], x="importance", y="feature", orientation="h", title="Feature importance (top 20)"), use_container_width=True)
        else:
            st.info("Choose settings and press **Train Model**.")

# ---------------- prediction ----------------
def book_form(prefix: str) -> dict:
    book = {}
    with st.expander("Categorical", expanded=True):
        cols = st.columns(3)
        for i, (k, opts) in enumerate(cats.items()):
            book[k] = cols[i % 3].selectbox(k, opts, index=opts.index(defaults[k]), key=f"{prefix}{k}")
    with st.expander("Numeric"):
        cols = st.columns(4)
        for i, (k, s) in enumerate(nums.items()):
            book[k] = cols[i % 4].number_input(k, float(s["min"]), float(s["max"]), float(s["median"]), key=f"{prefix}{k}")
    with st.expander("Flags"):
        cols = st.columns(5)
        for i, k in enumerate(flags):
            book[k] = int(cols[i % 5].checkbox(k, value=bool(defaults[k]), key=f"{prefix}{k}"))
    return book


with tab_pred:
    if not h["model_available"] and not st.session_state.get("train_result"):
        st.warning("Train a model first.")
    st.subheader("Single book")
    single = book_form("p_")
    if st.button("Predict price", type="primary"):
        r = safe(client.predict, single)
        if r:
            st.metric("Predicted price", f"{r['predicted_price']:.2f} {r['currency']}", help=f"model: {r['model_name']}")
    st.subheader("Batch")
    up = st.file_uploader("CSV with feature columns", type="csv")
    use_sample = st.button("Use 200 sample books from dataset")
    batch = None
    if up is not None:
        batch = pd.read_csv(up)
    elif use_sample:
        batch = pd.DataFrame(safe(client.sample, 200)["books"])
    if batch is not None:
        recs = batch.drop(columns=["price"], errors="ignore").astype(object).where(batch.notna(), None).to_dict("records")
        r = safe(client.predict_batch, recs)
        if r:
            out = batch.copy(); out["predicted_price"] = r["predictions"]
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions CSV", out.to_csv(index=False), "predictions.csv", "text/csv")

# ---------------- analytics ----------------
with tab_an:
    if not h["model_available"] and not st.session_state.get("train_result"):
        st.warning("Train a model first.")
        st.stop()
    an_feats = st.multiselect("Analytics features", FEATURES, default=["genre", "condition", "pub_year"], key="an_feats")
    st.caption("Changing these controls never retrains the model.")
    an_cats = [f for f in an_feats if f in cats or f in flags]
    an_nums = [f for f in an_feats if f in nums]
    if an_cats:
        st.subheader("Aggregation by category (test set)")
        g = st.selectbox("Group by", an_cats)
        rows_ = safe(client.aggregate, g)
        if rows_:
            df = pd.DataFrame(rows_)
            st.dataframe(df, use_container_width=True)
            st.plotly_chart(px.bar(df.melt(g, ["mean_actual", "mean_predicted"]), x=g, y="value", color="variable", barmode="group"), use_container_width=True)
            st.download_button("Download aggregation CSV", df.to_csv(index=False), f"agg_{g}.csv", "text/csv")
    if an_nums:
        st.subheader("Sensitivity (other characteristics fixed)")
        f = st.selectbox("Numeric feature", an_nums)
        pts = safe(client.sensitivity, defaults, f)
        if pts:
            df = pd.DataFrame(pts)
            st.plotly_chart(px.line(df, x="value", y="predicted_price", markers=True, title=f"Price vs {f} (baseline = median/mode book)"), use_container_width=True)
            st.download_button("Download sensitivity CSV", df.to_csv(index=False), f"sens_{f}.csv", "text/csv")

# ---------------- logs ----------------
with tab_log:
    st.subheader("Calls made by this UI")
    if st.session_state.call_log:
        st.dataframe(pd.DataFrame(st.session_state.call_log).iloc[::-1], use_container_width=True)
    if st.button("Fetch server logs"):
        lines = safe(client.server_logs)
        if lines:
            st.code("\n".join(lines), language="text")
