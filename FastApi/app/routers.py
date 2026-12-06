from fastapi import APIRouter, HTTPException

from app.services.agent import run_agent
from app.services.rag import IndexNotReadyError
from app.schemas import QuestionRequest, AnswerResponse


router = APIRouter()


@router.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    try:
        return run_agent(request.question)

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except IndexNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada layanan AI. Silakan coba kembali."
        ) from None