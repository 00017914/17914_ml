import streamlit as st
import pandas as pd
from pipeline_utils import require,make_model,save_stage,f1_score,accuracy_score
st.title('5. Model training')
X,y,(train,val,test),b=require('features')
names=st.multiselect('Algorithms',['Naive Bayes','Logistic Regression','Linear SVM','Extra Trees'],default=['Naive Bayes','Logistic Regression','Extra Trees'])
C=st.selectbox('C (linear models)',[.1,1.,10.],index=1); alpha=st.selectbox('Naive Bayes alpha',[.1,1.,10.],index=1); trees=st.slider('Extra Trees estimators',50,200,100,50); depth=st.slider('Maximum tree depth',10,50,30,10)
if st.button('Train and compare',disabled=not names):
    models={}; rows=[]
    with st.spinner('Training models...'):
        for name in names:
            m=make_model(name,b,C,trees,depth,alpha); m.fit(X[train],y[train]); models[name]=m
            rows.append({'Model':name,'Training F1':f1_score(y[train],m.predict(X[train]),average='macro'),'Validation F1':f1_score(y[val],m.predict(X[val]),average='macro'),'Validation accuracy':accuracy_score(y[val],m.predict(X[val]))})
    scores=pd.DataFrame(rows).sort_values('Validation F1',ascending=False); winner=scores.iloc[0].Model
    save_stage('trained',({**b,'model':models[winner],'model_name':winner,'classes':models[winner].classes_},scores))
if 'trained' in st.session_state:
    bundle,scores=st.session_state.trained; st.dataframe(scores); st.bar_chart(scores.set_index('Model')[['Training F1','Validation F1']]); st.success('Selected by validation F1: '+bundle['model_name'])
st.caption('Interactive settings are manual hyperparameter experiments, not the original notebook search. Avoid repeatedly selecting settings using test scores.')
