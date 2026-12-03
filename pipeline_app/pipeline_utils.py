from pathlib import Path
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import ExtraTreesClassifier
ROOT = Path(__file__).resolve().parent.parent
BEHAV = ['sequence_length','unique_api_count','api_diversity','max_api_frequency']
LOG = ['sequence_length','unique_api_count','max_api_frequency']
STAGES = ['raw','clean','features','trained','evaluation']
def save_stage(key, value):
    # Changing an earlier stage invalidates all downstream results.
    for later in STAGES[STAGES.index(key)+1:]:
        st.session_state.pop(later, None)
    st.session_state[key] = value

def require(key):
    if key not in st.session_state:
        st.info('Complete the preceding pipeline stage first.')
        st.stop()
    return st.session_state[key]

def stats(trace):
    calls = trace.split(); c = Counter(calls); length = len(calls)
    return dict(sequence_length=length, unique_api_count=len(c), api_diversity=len(c)/max(1,length), max_api_frequency=max(c.values(),default=0))

def clean_data(df):
    d = df.dropna(subset=['sequence','family']).copy()
    d['sequence'] = d.sequence.astype(str).map(lambda x: ' '.join(x.split()))
    d['family'] = d.family.astype(str).str.strip()
    d = d[(d.sequence != '') & (d.family != '')]
    d['hash'] = d.sequence.map(lambda x: hashlib.sha256(x.encode()).hexdigest())
    conflicts = d.groupby('hash').family.nunique()
    d = d[~d.hash.isin(conflicts[conflicts>1].index)]
    return d.drop_duplicates('hash').reset_index(drop=True)

def split_data(d, train_fraction=.7):
    ids = np.arange(len(d)); y = d.family.to_numpy()
    train, rest = train_test_split(ids, train_size=train_fraction, stratify=y, random_state=42)
    val, test = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=42)
    if any(set(y[i]) != set(y) for i in [train,val,test]):
        raise ValueError('Each partition must contain every class. Supply more samples per family.')
    return train,val,test

def config(uni=True, bi=True, behaviour=True, log=True):
    return {'unigram_hasher':FeatureHasher(n_features=1024,input_type='dict',alternate_sign=False,dtype=np.float32) if uni else None,
            'bigram_hasher':FeatureHasher(n_features=8192,input_type='dict',alternate_sign=False,dtype=np.float32) if bi else None,
            'behavioural_features':BEHAV if behaviour else [], 'log_columns':LOG if log and behaviour else []}

def extract(traces, bundle):
    # Preserve API-call case and use the exact training bigram separator.
    traces = list(traces); parts=[]
    for key, bigram in [('unigram_hasher',False),('bigram_hasher',True)]:
        hasher=bundle.get(key)
        if hasher is not None:
            def counts():
                for trace in traces:
                    calls=trace.split()
                    yield Counter(f'{a}__{b}' for a,b in zip(calls,calls[1:])) if bigram else Counter(calls)
            parts.append(hasher.transform(counts()))
    names=bundle['behavioural_features']
    if names:
        b=pd.DataFrame([stats(t) for t in traces])[names]
        for col in bundle['log_columns']:
            b[col]=np.log1p(b[col])
        parts.append(csr_matrix(b.to_numpy(dtype=np.float32)))
    if not parts: raise ValueError('Select at least one feature group.')
    X=hstack(parts,format='csr').astype(np.float32)
    if 'n_features' in bundle and X.shape[1]!=bundle['n_features']: raise ValueError('Feature dimension mismatch')
    return X

def make_model(name,bundle,C,trees,depth,alpha):
    n_api=sum(bundle[k].n_features for k in ['unigram_hasher','bigram_hasher'] if bundle[k] is not None)
    transforms=[]
    if n_api: transforms.append(('api',TfidfTransformer(),slice(0,n_api)))
    if bundle['behavioural_features']: transforms.append(('behaviour',MaxAbsScaler(),slice(n_api,bundle['n_features'])))
    models={'Naive Bayes':MultinomialNB(alpha=alpha),'Logistic Regression':LogisticRegression(C=C,max_iter=2000,random_state=42),'Linear SVM':LinearSVC(C=C,random_state=42),'Extra Trees':ExtraTreesClassifier(n_estimators=trees,max_depth=depth,random_state=42,n_jobs=1)}
    return Pipeline([('preprocessing',ColumnTransformer(transforms,sparse_threshold=1.0)),('classifier',models[name])])

@st.cache_resource
def pretrained():
    b=joblib.load(ROOT/'models/coursework_model.joblib')
    if b['sklearn_version']!=sklearn.__version__: raise ValueError('Use the same scikit-learn version as training.')
    return b

def show_csv(name):
    path=ROOT/'results'/name
    if path.exists(): st.dataframe(pd.read_csv(path),use_container_width=True)
    else: st.info(f'Export {name} from the training notebook to display it.')
