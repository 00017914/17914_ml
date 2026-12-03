import streamlit as st
import pandas as pd
import plotly.express as px
from pipeline_utils import require,show_csv,save_stage,classification_report,confusion_matrix,accuracy_score,f1_score
st.title('6. Evaluation')
mode=st.radio('Experiment',['Saved coursework results','Interactive model'])
if mode=='Saved coursework results':
    for title,name in [('Validation','coursework_validation_results.csv'),('Testing','coursework_test_results.csv'),('Class report','coursework_classification_report.csv'),('Cleaning','coursework_cleaning_summary.csv')]:
        st.subheader(title); show_csv(name)
else:
    b,scores=require('trained'); X,y,(_,_,test),_=require('features'); st.dataframe(scores)
    if st.button('Evaluate held-out test set'):
        pred=b['model'].predict(X[test]); classes=b['classes']; save_stage('evaluation',(accuracy_score(y[test],pred),f1_score(y[test],pred,average='macro'),pd.DataFrame(classification_report(y[test],pred,output_dict=True,zero_division=0)).T,confusion_matrix(y[test],pred,labels=classes)))
    if 'evaluation' in st.session_state:
        acc,f1,report,cm=st.session_state.evaluation; st.metric('Test accuracy',f'{acc:.2%}'); st.metric('Test macro F1',f'{f1:.2%}'); st.dataframe(report); st.plotly_chart(px.imshow(cm,x=b['classes'],y=b['classes'],text_auto=True,labels={'x':'Predicted','y':'Actual'}))
