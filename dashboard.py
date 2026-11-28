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
import pandas as pd
import re
import io
import zipfile
from urllib.request import urlopen
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, classification_report, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI/ML Portfolio", page_icon="🤖", layout="wide")
st.title("AI & Machine Learning Lab")
st.caption("Portfolio 2.0 • Applied ML experiments and interactive demos")
project = st.sidebar.radio("Choose a project", ["Resume Analyzer", "Electricity Demand", "Document Chatbot", "Digit Recognition", "Spam Detection", "Generative AI PDF Chatbot"])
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
if project=="Generative AI PDF Chatbot":
    from pdf_rag import render
    render()
elif project=="Resume Analyzer":
    resume=st.text_area("Resume text")
    job=st.text_area("Job description")
    if st.button("Compare"):
        score=runpy.run_path(str(root/"resume-analyzer/app.py"))["score"](resume,job)
        st.metric("Text similarity",f"{score:.1%}")
        skills = ["python","sql","pandas","numpy","machine learning","deep learning","tensorflow","pytorch","scikit-learn","git","docker","aws","nlp","excel","java","javascript","power bi"]
        def contains(text, skill):
            return bool(re.search(r"(?<!\w)"+re.escape(skill)+r"(?!\w)",text.lower()))
        required = [k for k in skills if contains(job,k)]
        st.write("Matched skills:", ", ".join(k for k in required if contains(resume,k)) or "None detected")
        st.write("Missing skill mentions:", ", ".join(k for k in required if not contains(resume,k)) or "None detected")
        st.caption("Fixed skill vocabulary; not a comprehensive skills assessment.")
    st.info("Lexical similarity only, not hiring probability. Avoid sensitive personal information.")
elif project=="Electricity Demand":
    temp=st.slider("Temperature (°C)",10,45,25)
    weekend=st.checkbox("Weekend")
    hour=st.slider("Hour",0,23,12)
    model=demand_model()
    st.metric("Estimated demand (synthetic kW)",f"{model.predict([[hour,temp,int(weekend)]])[0]:.1f}")
    st.line_chart(model.predict([[h,temp,int(weekend)] for h in range(24)]))
    st.caption("Hourly scenario at constant temperature; trained on simulated data.")
    st.subheader("Real-data experiment")
    st.markdown("Download the [UCI household power consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), extract the text file, and upload it below.")
    uploaded = st.file_uploader("Household power data (.txt or .csv)",type=["txt","csv"])
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded,sep=None,engine="python",na_values="?")
            frame["timestamp"] = pd.to_datetime(frame["Date"].astype(str)+" "+frame["Time"].astype(str),dayfirst=True,errors="coerce")
            frame["Global_active_power"] = pd.to_numeric(frame["Global_active_power"],errors="coerce")
            y = frame.dropna(subset=["timestamp"]).set_index("timestamp")["Global_active_power"].sort_index().resample("h").mean().dropna()
            data = pd.DataFrame({"target":y,"hour":y.index.hour,"weekday":y.index.dayofweek})
            if len(data)<100:
                st.warning("At least 100 valid hourly observations required.")
            else:
                n=int(len(data)*.8)
                X=data[["hour","weekday"]]
                for name,m in [("Ridge",Ridge()),("Random forest",RandomForestRegressor(n_estimators=50,random_state=42,n_jobs=1))]:
                    m.fit(X.iloc[:n],y.iloc[:n])
                    pred=m.predict(X.iloc[n:])
                    st.metric(name+" test MAE (kW)",f"{mean_absolute_error(y.iloc[n:],pred):.3f}")
                    if name=="Random forest":
                        st.line_chart(pd.DataFrame({"Actual":y.iloc[n:].to_numpy(),"Predicted":pred}).tail(168))
                st.caption("Chronological holdout; calendar-only household demand estimation, not grid-scale forecasting.")
        except Exception as e:
            st.error("Could not read the expected UCI dataset format: "+str(e))
elif project=="Document Chatbot":
    doc=st.text_area("Document (one passage per line)")
    pdf=st.file_uploader("Or upload a PDF (text-based)",type=["pdf"])
    question=st.text_input("Question")
    if st.button("Find answer"):
        if pdf:
            try:
                reader=PdfReader(pdf)
                passages=[]
                for i,page in enumerate(reader.pages[:100]):
                    words=(page.extract_text() or "").split()
                    for j in range(0,len(words),120):
                        passages.append((i+1," ".join(words[j:j+150])))
                if not passages or not question.strip():
                    st.warning("Enter a question and use a PDF with selectable text.")
                else:
                    vec=TfidfVectorizer().fit([p[1] for p in passages])
                    scores=cosine_similarity(vec.transform([question]),vec.transform([p[1] for p in passages]))[0]
                    for i in scores.argsort()[-3:][::-1]:
                        if scores[i]>0:
                            st.markdown(f"**Page {passages[i][0]}**")
                            st.write(passages[i][1])
                    if scores.max()==0:
                        st.info("No matching passage found.")
            except Exception as e:
                st.error("PDF extraction failed: "+str(e))
        else:
            st.write(runpy.run_path(str(root/"document-chatbot/app.py"))["answer"](doc,question))
    st.caption("Extractive retrieval, not a generative LLM.")
elif project=="Digit Recognition":
    model,X,y=digit_model()
    i=st.slider("Held-out sample",0,len(y)-1,0)
    st.image(np.kron(X[i].reshape(8,8)/16,np.ones((20,20))),clamp=True)
    st.metric("Prediction",int(model.predict(X[i:i+1])[0]))
    st.write("Actual digit:",int(y[i]))
    st.metric("Held-out accuracy",f"{accuracy_score(y,model.predict(X)):.1%}")
    st.subheader("Model comparison")
    if st.button("Evaluate three models"):
        features,labels=load_digits(return_X_y=True)
        a,b,c,d=train_test_split(features,labels,test_size=.2,random_state=42,stratify=labels)
        results=[]
        for name,m in [("SVM",make_pipeline(StandardScaler(),SVC())),("Random forest",RandomForestClassifier(n_estimators=100,random_state=42)),("Logistic regression",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)))]:
            m.fit(a,c)
            pred=m.predict(b)
            results.append({"Model":name,"Accuracy":accuracy_score(d,pred)})
            if name=="SVM":
                st.write("SVM confusion matrix (rows actual, columns predicted)")
                st.dataframe(pd.DataFrame(confusion_matrix(d,pred)))
        st.bar_chart(pd.DataFrame(results).set_index("Model"))
else:
    data=runpy.run_path(str(root/"spam-detection/app.py"))
    model=make_pipeline(TfidfVectorizer(),MultinomialNB()).fit(data["messages"],data["labels"])
    msg=st.text_area("Message")
    if st.button("Classify") and msg.strip():
        st.metric("Prediction",model.predict([msg])[0])
    st.warning("Toy training data: demonstration only, not a reliable spam filter.")
    st.subheader("Real SMS dataset experiment")
    st.markdown("[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)")
    if st.button("Train and evaluate on UCI SMS data"):
        try:
            with urlopen("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",timeout=30) as response:
                raw=response.read(5000000)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                frame=pd.read_csv(archive.open("SMSSpamCollection"),sep="\t",header=None,names=["label","message"],quoting=3)
            frame=frame.drop_duplicates(subset=["message"]).dropna()
            a,b,c,d=train_test_split(frame.message,frame.label,test_size=.2,random_state=42,stratify=frame.label)
            for name,est in [("Naive Bayes",MultinomialNB()),("Logistic regression",LogisticRegression(max_iter=1000,class_weight="balanced"))]:
                m=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),est).fit(a,c)
                st.write(name)
                st.dataframe(pd.DataFrame(classification_report(d,m.predict(b),output_dict=True,zero_division=0)).T)
                if msg.strip():
                    st.write("Your message prediction:",m.predict([msg])[0])
        except Exception as e:
            st.error("Dataset download or training failed: "+str(e))
