from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import nest_asyncio
from main import run_agent

nest_asyncio.apply()

app = FastAPI(
    title="Enterprise AI Platform API",
    description="LangGraph + LangChain + RAG + FastAPI",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    status: str
    query: str
    response: str

@app.get("/")
def root():
    return {
        "message": "Enterprise AI Platform",
        "status": "running",
        "tech": ["LangGraph", "LangChain", "RAG", "FastAPI", "Groq"],
        "endpoints": ["/chat", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):
    try:
        response = run_agent(request.query)
        return QueryResponse(
            status="success",
            query=request.query,
            response=response
        )
    except Exception as e:
        return QueryResponse(
            status="error",
            query=request.query,
            response=str(e)
        )

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)