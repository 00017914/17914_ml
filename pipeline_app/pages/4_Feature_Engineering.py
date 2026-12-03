import streamlit as st
from pipeline_utils import require,config,extract,save_stage
st.title('4. Feature engineering')
d,splits=require('clean')
uni=st.checkbox('Hashed unigrams (1024)',True); bi=st.checkbox('Hashed bigrams (8192)',True); beh=st.checkbox('Behavioural features (4)',True); log=st.checkbox('Log-transform count features',True)
st.write('TF-IDF and MaxAbsScaler are fitted during training, not on the full dataset.')
if st.button('Extract features'):
    try:
        b=config(uni,bi,beh,log); X=extract(d.sequence,b); b['n_features']=X.shape[1]; save_stage('features',(X,d.family.to_numpy(),splits,b))
    except ValueError as e: st.error(str(e))
if 'features' in st.session_state:
    X,y,splits,b=st.session_state.features; st.write('Matrix shape:',X.shape,'Nonzero values:',X.nnz); st.dataframe(X[:5,:20].toarray())
