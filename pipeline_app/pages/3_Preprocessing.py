import streamlit as st
from pipeline_utils import require,clean_data,split_data,save_stage
st.title('3. Preprocessing')
d=require('raw'); fraction=st.slider('Training proportion',60,80,70,5)/100
st.write('Missing/empty rows, conflicting labels and exact duplicates are removed to protect evaluation. Remaining data is split equally into validation and test sets.')
if st.button('Clean and split'):
    try:
        clean=clean_data(d); splits=split_data(clean,fraction); save_stage('clean',(clean,splits))
    except ValueError as e: st.error(str(e))
if 'clean' in st.session_state:
    clean,splits=st.session_state.clean
    st.write({'Original':len(d),'Cleaned':len(clean),'Removed':len(d)-len(clean)})
    st.bar_chart(clean.family.value_counts())
    for name,ids in zip(['Train','Validation','Test'],splits): st.write(name,len(ids),clean.iloc[ids].family.value_counts())
