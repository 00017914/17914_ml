import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix, hstack
from streamlit_engine import CELLS

st.set_page_config(page_title="Malware Behaviour Lab", layout="wide")
PAGES = ["Home", "Data exploration", "Data preparation", "Model training", "Malware prediction", "Model evaluation"]
if "page" not in st.session_state: st.session_state.page = PAGES[0]
if "workspace" not in st.session_state: st.session_state.workspace = {}
if "done" not in st.session_state: st.session_state.done = set()
ns = st.session_state.workspace
done = st.session_state.done

def go(page):
    st.session_state.page = page

def run_cells(indices):
    # Route notebook tables, messages and figures into Streamlit; restore pyplot afterwards.
    original_show = plt.show
    def show(*args, **kwargs):
        fig = plt.gcf()
        for ax in fig.axes:
            if ax.get_title() and not ax.get_xlabel(): ax.set_xlabel("Category / feature")
            if ax.get_title() and not ax.get_ylabel(): ax.set_ylabel("Value")
        st.pyplot(fig)
        plt.close(fig)
    ns.update(display=lambda obj: st.dataframe(obj), print=lambda *args, **kwargs: st.write(" ".join(map(str,args))))
    plt.show = show
    try:
        for i in indices:
            exec(compile(CELLS[i], f"notebook_cell_{i}", "exec"), ns)
    finally:
        plt.show = original_show
        plt.close("all")

def execute(indices, mark):
    try:
        with st.spinner("Processing notebook workflow…"):
            run_cells(indices)
        done.add(mark)
        return True
    except Exception as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return False

st.sidebar.title("Malware Behaviour Lab")
for p in PAGES:
    st.sidebar.button(p, key="nav_"+p, on_click=go, args=(p,), use_container_width=True)
page = st.session_state.page
st.title(page)
if page == "Home":
    st.write("Classify eight malware families from API call traces using the coursework notebook workflow.")
    st.info("Start with Data exploration, then prepare data, train models, and explore predictions and evaluation.")
    st.button("Start data exploration", on_click=go, args=(PAGES[1],))
    st.caption("Required files: all_analysis_data.txt and labels (1).csv in the project root. No executable malware is needed.")
elif page == "Data exploration":
    if st.button("Load dataset and display EDA", type="primary"):
        done.clear(); ns.clear()
        execute([2,4,6,7,9,10,11,12], "data")
    if "data" in done:
        families = sorted(ns["eda_df"].family.dropna().unique())
        selected = st.multiselect("Filter malware families", families, default=families)
        subset = ns["eda_df"][ns["eda_df"].family.isin(selected)]
        st.dataframe(subset.head(30))
        st.bar_chart(subset.family.value_counts(), x_label="Malware family", y_label="Samples")
        if st.button("Show all original EDA graphs again"): execute([6,7,9,10,11,12], "data")
elif page == "Data preparation":
    if "data" not in done: st.warning("Load the dataset on Data exploration first.")
    else:
        st.write("Fixed notebook features: 1,024 unigrams, 8,192 bigrams, five behavioural features. Exact duplicate and conflicting traces are removed.")
        with st.form("prep"):
            log = st.checkbox("Log1p count features", True)
            tfidf = st.checkbox("TF-IDF API features", True)
            scale = st.checkbox("MaxAbsScaler behavioural features", True)
            submit = st.form_submit_button("Prepare data and display graphs")
        if submit:
            done.difference_update({"prepared","trained"})
            ns.update(use_log=log,use_tfidf=tfidf,use_scale=scale)
            execute([14,16,18,19,21,22,23,24], "prepared")
        if "prepared" in done:
            st.success(f"Prepared matrix: {ns['X'].shape}; active log/TF-IDF/scaling: {ns['use_log']}/{ns['use_tfidf']}/{ns['use_scale']}")
            if st.button("Show preprocessing graphs again"): execute([19,22,23,24], "prepared")
elif page == "Model training":
    if "prepared" not in done: st.warning("Prepare the data first.")
    else:
        tune = st.checkbox("Optimise hyperparameters using notebook grids", True)
        st.write("Baseline, Naive Bayes, Logistic Regression, Linear SVM and Extra Trees. Selection uses validation Macro F1 only.")
        if st.button("Train and evaluate all models", type="primary"):
            done.discard("trained"); ns["tune"] = tune
            if execute([27,28,30,32,33,34,38,39,40,41,42,43,44], "trained"):
                st.success("Training complete")
        if "trained" in done:
            st.write("Selected model:", ns["final_model_name"])
            st.dataframe(ns["default_results"])
            st.dataframe(ns["test_results"])
elif page == "Malware prediction":
    samples = {"File operations":"NtOpenFile NtReadFile NtReadFile NtClose", "Registry operations":"RegOpenKeyExW RegQueryValueExW RegCloseKey", "File writing":"CreateFileW WriteFile CloseHandle"}
    sample = st.selectbox("Sample API sequence", list(samples))
    trace = st.text_area("Space-separated API calls", samples[sample], key="trace_"+sample)
    if "trained" not in done: st.warning("Train models before predicting.")
    else:
        model = st.selectbox("Model", list(ns["grids"]), index=list(ns["grids"]).index(ns["final_model_name"]))
        if st.button("Predict malware family", type="primary"):
            calls = trace.split()
            if not calls: st.error("Enter at least one API call.")
            else:
                counts = Counter(calls); length=len(calls); unique=len(counts)
                values = np.array([length,unique,unique/length,1-unique/length,max(counts.values())],dtype=np.float32)
                st.dataframe(pd.DataFrame({"Feature":ns["behavioural_features"],"Value":values}))
                if ns["use_log"]: values[[0,1,4]]=np.log1p(values[[0,1,4]])
                row=hstack([ns["unigram_hasher"].transform([counts]),ns["bigram_hasher"].transform([Counter(f"{a}__{b}" for a,b in zip(calls,calls[1:]))]),csr_matrix(values.reshape(1,-1))],format="csr")
                fitted=ns["final_models"][model]
                st.success("Predicted family: "+str(fitted.predict(row)[0]))
                if hasattr(fitted,"predict_proba"):
                    st.bar_chart(pd.Series(fitted.predict_proba(row)[0],index=fitted.classes_,name="Probability"),x_label="Family",y_label="Estimated probability")
    st.caption("Examples are illustrative API sequences, not verified malware samples. The classifier cannot identify benign or unknown families.")
elif page == "Model evaluation":
    if "trained" not in done: st.warning("Train models first.")
    else:
        st.write("Validation-selected model:",ns["final_model_name"])
        st.dataframe(ns["test_results"])
        st.download_button("Download test metrics CSV",ns["test_results"].to_csv(),"test_results.csv")
        group=st.selectbox("Evaluation graphs",["All notebook graphs","Confusion matrices","Development stages","Per-family metrics","Classification difficulty"])
        groups={"All notebook graphs":[33,34,38,39,40,41,42,43,44],"Confusion matrices":[33,34],"Development stages":[38,39,40],"Per-family metrics":[41,42],"Classification difficulty":[43,44]}
        execute(groups[group],"trained")
        st.caption("Test scores are for evaluation only, not model selection. Difficulty is 1 − mean per-family F1 across the four models.")
left,right=st.columns(2)
i=PAGES.index(page)
if i: left.button("← Previous page",on_click=go,args=(PAGES[i-1],))
if i<len(PAGES)-1: right.button("Next page →",on_click=go,args=(PAGES[i+1],))
