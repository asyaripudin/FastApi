from fastapi import FastAPI
from app.routers import router


app = FastAPI(
    title="NusantaraCare AI Assistant",
    description="GenAI RAG Agentic Assistant for NusantaraCare",
    version="1.0.0"
)

app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "NusantaraCare AI Assistant API is running"
    }