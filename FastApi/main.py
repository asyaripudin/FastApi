from fastapi import FastAPI

app = FastAPI(
    title="Final Project AI Engineer",
    description="Learning AI Engineer using FastAPI",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to Final Project AI Engineer"
    }

@app.get("/hello")
def hello():
    return {
        "message": "Hello AI Engineer!"
    }