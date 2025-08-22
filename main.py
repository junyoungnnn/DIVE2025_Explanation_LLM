from fastapi import FastAPI
from pydantic import BaseModel
from llm import get_ai_response

app = FastAPI(title="보증사고 위험률 설명 API")

class Query(BaseModel):
    question: str

# 예측 결과 설명 엔드포인트
@app.post("/explain")
def ask(query: Query):
    response = ""
    for chunk in get_ai_response(query.question):
        response += chunk
    return {"answer": response}


@app.get("/")
def root():
    return {"status": "running100"}