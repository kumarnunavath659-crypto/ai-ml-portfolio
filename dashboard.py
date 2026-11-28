import streamlit as st
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import MultinomialNB
from pathlib import Path
import runpy

st.set_page_config(page_title="AI/ML Portfolio", page_icon="🤖", layout="wide")
st.title("AI & Machine Learning Lab")
st.caption("Interactive Python learning projects")
project = st.sidebar.radio("Choose a project", ["Resume Analyzer", "Electricity Demand", "Document Chatbot", "Digit Recognition", "Spam Detection"])
root = Path(__file__).parent

@st.cache_resource
def digit_model():
    X,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    m=make_pipeline(StandardScaler(),SVC()).fit(a,c)
    return m,b,d

@st.cache_resource
def demand_model():
    rng=np.random.default_rng(42)
    t=np.arange(2160)
    h=t%24
    temp=25+6*np.sin(2*np.pi*(h-6)/24)+rng.normal(0,2,len(t))
    w=(t//24%7>=5).astype(int)
    y=100+2*temp+20*np.sin(2*np.pi*(h-12)/24)-10*w+rng.normal(0,5,len(t))
    return RandomForestRegressor(n_estimators=100,random_state=42).fit(np.column_stack([h,temp,w]),y)

st.header(project)
if project=="Resume Analyzer":
    resume=st.text_area("Resume text")
    job=st.text_area("Job description")
    if st.button("Compare"):
        score=runpy.run_path(str(root/"resume-analyzer/app.py"))["score"](resume,job)
        st.metric("Text similarity",f"{score:.1%}")
    st.info("Lexical similarity only, not hiring probability. Avoid sensitive personal information.")
elif project=="Electricity Demand":
    temp=st.slider("Temperature (°C)",10,45,25)
    weekend=st.checkbox("Weekend")
    hour=st.slider("Hour",0,23,12)
    model=demand_model()
    st.metric("Estimated demand (synthetic kW)",f"{model.predict([[hour,temp,int(weekend)]])[0]:.1f}")
    st.line_chart(model.predict([[h,temp,int(weekend)] for h in range(24)]))
    st.caption("Hourly scenario at constant temperature; trained on simulated data.")
elif project=="Document Chatbot":
    doc=st.text_area("Document (one passage per line)")
    question=st.text_input("Question")
    if st.button("Find answer"):
        st.write(runpy.run_path(str(root/"document-chatbot/app.py"))["answer"](doc,question))
    st.caption("Extractive retrieval, not a generative LLM.")
elif project=="Digit Recognition":
    model,X,y=digit_model()
    i=st.slider("Held-out sample",0,len(y)-1,0)
    st.image(np.kron(X[i].reshape(8,8)/16,np.ones((20,20))),clamp=True)
    st.metric("Prediction",int(model.predict(X[i:i+1])[0]))
    st.write("Actual digit:",int(y[i]))
    st.metric("Held-out accuracy",f"{accuracy_score(y,model.predict(X)):.1%}")
else:
    data=runpy.run_path(str(root/"spam-detection/app.py"))
    model=make_pipeline(TfidfVectorizer(),MultinomialNB()).fit(data["messages"],data["labels"])
    msg=st.text_area("Message")
    if st.button("Classify") and msg.strip():
        st.metric("Prediction",model.predict([msg])[0])
    st.warning("Toy training data: demonstration only, not a reliable spam filter.")
