from fastapi import FastAPI
from pydantic import BaseModel
from llm import get_ai_response

app = FastAPI()

class Query(BaseModel):
    question: str

# 예측 결과 분석 엔드포인트
@app.post("/analysis")
def ask(query: Query):
    response = ""
    for chunk in get_ai_response(query.question):
        response += chunk
    return {"answer": response}


@app.get("/")
def root():
    return {"status": "running100"}