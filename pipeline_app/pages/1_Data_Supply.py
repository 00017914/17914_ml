import pandas as pd
import streamlit as st
from pipeline_utils import ROOT,save_stage
st.title('1. Data supply')
st.write('Upload a CSV with columns sequence and family, or paired TXT traces and headerless CSV labels. One trace per row.')
mode=st.radio('Source',['CSV upload','Paired upload','Local coursework files'])
if mode=='CSV upload':
    csv=st.file_uploader('Labelled CSV',type='csv')
else:
    if mode=='Paired upload':
        traces=st.file_uploader('API traces',type='txt'); labels=st.file_uploader('Labels',type='csv')
    else:
        traces=ROOT/'all_analysis_data.txt'; labels=ROOT/'labels (1).csv'
        if not labels.exists(): labels=ROOT/'labels.csv'
    limit=st.number_input('Maximum rows to load',min_value=100,max_value=3000,value=1000,step=100)
if st.button('Load data'):
    try:
        if mode=='CSV upload':
            d=pd.read_csv(csv,nrows=3001)
            if len(d)>3000: raise ValueError('Use at most 3000 rows for interactive experiments.')
            d=d[['sequence','family']]
        else:
            import itertools
            y=pd.read_csv(labels,header=None,nrows=int(limit))[0]
            if mode=='Local coursework files':
                with traces.open(encoding='utf-8') as f: lines=list(itertools.islice(f,int(limit)))
            else: lines=traces.getvalue().decode('utf-8').splitlines()[:int(limit)]
            if len(lines)!=len(y): raise ValueError('Trace and label counts differ.')
            d=pd.DataFrame({'sequence':lines,'family':y})
        if d.sequence.fillna('').astype(str).str.len().sum()>40_000_000: raise ValueError('Interactive data exceeds 40 million characters; use a smaller subset.')
        save_stage('raw',d)
    except Exception as e: st.error(str(e))
if 'raw' in st.session_state:
    d=st.session_state.raw
    st.metric('Rows',len(d)); st.dataframe(d.assign(sequence=d.sequence.astype(str).str.slice(0,150)).head(20))
    st.caption('Local mode reads a prefix, not a representative random sample. Use a balanced subset for experiments.')
