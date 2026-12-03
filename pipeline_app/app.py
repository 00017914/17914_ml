import streamlit as st
from pipeline_utils import ROOT, STAGES
st.set_page_config(page_title='Malware classification pipeline',layout='wide')
st.title('Malware behaviour classification')
st.write('Explore the complete supervised learning workflow, from labelled API traces to family predictions.')
st.info('Use pages 1–7 for an interactive experiment. Pages 6–7 also support the saved coursework model.')
for stage in STAGES:
    st.write(('✓ ' if stage in st.session_state else '○ ')+stage.title())
st.caption('Coursework model available: '+str((ROOT/'models/coursework_model.joblib').exists()))
st.warning('This is family classification, not benign/malicious detection. No executable files are run.')
