# app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Load pre-trained pipeline
pipeline = joblib.load("model/model.joblib")

app = FastAPI(title="Subject Validator API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5100", "https://bibliook.ashishsigdel.com.np", "bibliook.vercel.app"], 
    allow_credentials=True,
    allow_methods=["GET", "POST"], 
    allow_headers=["*"],
)

class SubjectInput(BaseModel):
    subject: str

@app.post("/verify-subject")
def verify_subject(data: SubjectInput):
    pred = pipeline.predict([data.subject])[0]
    prob = pipeline.predict_proba([data.subject])[0][1]
    return {"subject": data.subject, "valid": int(pred), "probability": round(prob, 4)}

@app.get("/")
@app.head("/")
def root():
    return {"status": "API running."}

@app.get("/health")
@app.head("/health")
def health_check():
    return {"status": "healthy", "service": "Subject Validator API"}