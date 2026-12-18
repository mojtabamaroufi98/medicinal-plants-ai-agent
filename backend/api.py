import os
import uuid
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIError, APITimeoutError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agent import (
    MissingServiceKey,
    build_plant_profile,
    generate_diet_plan,
    identify_plant,
    run_agent,
    search_disease,
    stream_agent_response,
)
from backend.plant_data import PLANTS


# تنظیمات لاگ
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# تعریف برنامه FastAPI
app = FastAPI(
    title="Medicinal Plant AI Agent API",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class ChatRequest(BaseModel):
    message: str
    history: list = Field(default_factory=list)


@app.exception_handler(MissingServiceKey)
async def missing_service_key(_request: Request, exc: MissingServiceKey):
    logger.error("Missing environment variable: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "سرویس هنوز پیکربندی نشده است."})


@app.exception_handler(APIError)
async def model_api_error(_request: Request, exc: APIError):
    logger.error("Model API failed: %s (status=%s)", type(exc).__name__, getattr(exc, "status_code", None))
    status = 504 if isinstance(exc, APITimeoutError) else 502
    return JSONResponse(status_code=status, content={"detail": "سرویس مدل پاسخ قابل استفاده‌ای نداد."})


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def home():
    return {"message": "Medicinal Plant AI Agent API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_agent(request: QuestionRequest):
    return {"answer": run_agent(request.question)}


@app.post("/api/chat")
def chat_agent(request: ChatRequest):
    return {"reply": run_agent(request.message), "structured": None}


@app.post("/ask-stream")
def ask_agent_stream(request: QuestionRequest):
    chunks = stream_agent_response(request.question)
    first_chunk = next(chunks, None)

    def body():
        if first_chunk is not None:
            yield first_chunk
        yield from chunks

    return StreamingResponse(body(), media_type="text/plain")


# شناسایی گیاه از تصویر
@app.post("/api/identify")
async def identify_plant_endpoint(
    image: UploadFile = File(...)
):
    file_path = f"/tmp/{uuid.uuid4()}.jpg"

    try:
        logger.info("Plant identification started")

        # بررسی فایل
        max_size = 10 * 1024 * 1024
        contents = await image.read(max_size + 1)

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="تصویر ارسالی خالی است."
            )

        if len(contents) > max_size:
            raise HTTPException(
                status_code=413,
                detail="حجم تصویر بیش از حد مجاز است."
            )

        logger.info(
            "Image received: %s bytes",
            len(contents)
        )

        # ذخیره موقت تصویر
        with open(file_path, "wb") as file:
            file.write(contents)

        logger.info("Calling identify_plant")

        # اجرای تابع شناسایی در Thread Pool
        identification = await run_in_threadpool(
            identify_plant,
            file_path
        )

        logger.info("Plant identification completed")

        if identification.get("error"):
            error_code = identification.get("error_code", "unknown")
            logger.warning("PlantNet identification failed: %s", error_code)
            status, detail = {
                "invalid_image": (400, "فایل ارسالی تصویر قابل پردازشی نیست."),
                "no_match": (422, "گیاهی در این تصویر شناسایی نشد."),
                "timeout": (504, "سرویس شناسایی گیاه به‌موقع پاسخ نداد."),
            }.get(error_code, (502, "سرویس شناسایی گیاه پاسخ قابل استفاده‌ای نداد."))
            raise HTTPException(status_code=status, detail=detail)

        if not identification.get("best_match"):
            raise HTTPException(
                status_code=502,
                detail="شناسایی گیاه ناموفق بود."
            )

        # ساخت پروفایل گیاه
        plant = await run_in_threadpool(
            build_plant_profile,
            identification
        )

        if plant is None:
            raise HTTPException(
                status_code=502,
                detail="اطلاعات کافی برای ساخت پروفایل گیاه دریافت نشد."
            )

        # استخراج میزان اطمینان
        plants = identification.get("plants", [])

        confidence = 0.0

        if plants:
            confidence = plants[0].get("confidence", 0.0)

        logger.info("Plant profile created successfully")

        return {
            "plant": plant,
            "confidence": confidence
        }

    except (HTTPException, MissingServiceKey, APIError):
        raise

    except Exception:
        logger.exception("Plant identification error")

        raise HTTPException(
            status_code=500,
            detail="خطا در شناسایی گیاه. لطفاً دوباره تلاش کنید."
        )

    finally:
        # حذف فایل موقت
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info("Temporary image deleted")
            except OSError:
                logger.exception("Could not delete temporary image")


@app.get("/api/plants")
def get_plants():
    return PLANTS


@app.get("/api/plants/{plant_id}")
def get_plant(plant_id: str):
    for plant in PLANTS:
        if plant["id"] == plant_id:
            return plant
    return {"error": "گیاه موردنظر پیدا نشد."}


@app.get("/api/diseases/search")
def disease_search(q: str):
    query = q.strip()
    if not query:
        return {
            "id": "empty",
            "title": "",
            "about": "لطفاً نام بیماری یا مشکل موردنظر را وارد کنید.",
            "relatedPlants": [],
            "nutritionTips": [],
            "cautions": [],
        }
    return search_disease(query)


class DietRequest(BaseModel):
    age: int | None = None
    gender: str | None = None
    heightCm: int | None = None
    weightKg: int | None = None
    goal: str
    activityLevel: str
    restrictions: str | None = None
    allergies: str | None = None


@app.post("/api/diet")
def diet(request: DietRequest):
    return generate_diet_plan(request.model_dump())
