import streamlit as st
import pandas as pd
from pipeline_utils import require,stats
st.title('2. Exploratory data analysis')
d=require('raw'); st.bar_chart(d.family.value_counts()); st.write('Missing values',d.isna().sum())
b=pd.DataFrame([stats(t) for t in d.sequence.fillna('').astype(str)])
st.dataframe(b.describe()); st.bar_chart(b.corr()); st.scatter_chart(b,x='sequence_length',y='unique_api_count')
