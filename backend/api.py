import os
import uuid
import logging
import time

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
    request_started_at = time.perf_counter()
    request_id = str(uuid.uuid4())
    file_path = f"/tmp/{request_id}.jpg"

    logger.info(
        "[%s] Image identification request started (filename=%r, content_type=%r)",
        request_id,
        image.filename,
        image.content_type,
    )

    try:
        # بررسی فایل ورودی
        max_size = 10 * 1024 * 1024
        contents = await image.read(max_size + 1)

        if not contents:
            logger.warning("[%s] Rejected empty image upload", request_id)
            raise HTTPException(status_code=400, detail="تصویر ارسالی خالی است.")

        if len(contents) > max_size:
            logger.warning("[%s] Rejected oversized image upload (%s bytes)", request_id, len(contents))
            raise HTTPException(status_code=413, detail="حجم تصویر بیش از حد مجاز است.")

        logger.info("[%s] Image received (%s bytes)", request_id, len(contents))

        with open(file_path, "wb") as file:
            file.write(contents)
        logger.info("[%s] Temporary upload saved", request_id)

        # مرحله اول: شناسایی تصویر با PlantNet
        plantnet_started_at = time.perf_counter()
        logger.info("[%s] Stage 1/2: calling PlantNet identification", request_id)
        identification = await run_in_threadpool(identify_plant, file_path)
        plantnet_duration = time.perf_counter() - plantnet_started_at

        if identification.get("error"):
            error_code = identification.get("error_code", "unknown")
            logger.error(
                "[%s] Stage 1/2 failed: PlantNet error_code=%s duration=%.2fs message=%s",
                request_id,
                error_code,
                plantnet_duration,
                identification.get("error"),
            )
            status, detail = {
                "invalid_image": (400, "فایل ارسالی تصویر قابل پردازشی نیست."),
                "no_match": (422, "گیاهی در این تصویر شناسایی نشد."),
                "timeout": (504, "سرویس شناسایی گیاه به‌موقع پاسخ نداد."),
                "rate_limited": (503, "محدودیت درخواست سرویس شناسایی گیاه اعمال شده است. کمی بعد دوباره تلاش کنید."),
                "authentication_error": (502, "احراز هویت سرویس شناسایی گیاه ناموفق بود. تنظیم کلید سرویس را بررسی کنید."),
                "invalid_response": (502, "پاسخ سرویس شناسایی گیاه قابل پردازش نبود."),
                "service_error": (502, "سرویس شناسایی گیاه پاسخ قابل استفاده‌ای نداد."),
            }.get(error_code, (502, "سرویس شناسایی گیاه پاسخ قابل استفاده‌ای نداد."))
            raise HTTPException(status_code=status, detail=detail)

        if not identification.get("best_match"):
            logger.error("[%s] PlantNet returned no best_match (duration=%.2fs)", request_id, plantnet_duration)
            raise HTTPException(status_code=502, detail="شناسایی گیاه ناموفق بود.")

        logger.info(
            "[%s] Stage 1/2 completed: PlantNet succeeded (duration=%.2fs)",
            request_id,
            plantnet_duration,
        )

        # مرحله دوم: ساخت پروفایل با Sarovi
        profile_started_at = time.perf_counter()
        logger.info("[%s] Stage 2/2: calling Sarovi to build plant profile", request_id)
        plant = await run_in_threadpool(build_plant_profile, identification)
        profile_duration = time.perf_counter() - profile_started_at

        if plant is None:
            logger.error(
                "[%s] Stage 2/2 failed: Sarovi returned an empty/unparseable profile (duration=%.2fs)",
                request_id,
                profile_duration,
            )
            raise HTTPException(
                status_code=502,
                detail="اطلاعات کافی برای ساخت پروفایل گیاه دریافت نشد.",
            )

        plants = identification.get("plants", [])
        confidence = plants[0].get("confidence", 0.0) if plants else 0.0

        logger.info(
            "[%s] Stage 2/2 completed: plant profile created (duration=%.2fs)",
            request_id,
            profile_duration,
        )
        logger.info(
            "[%s] Image identification succeeded (total_duration=%.2fs)",
            request_id,
            time.perf_counter() - request_started_at,
        )

        return {"plant": plant, "confidence": confidence}

    except (HTTPException, MissingServiceKey, APIError):
        raise

    except Exception:
        logger.exception("[%s] Unexpected image identification failure", request_id)
        raise HTTPException(
            status_code=500,
            detail="خطا در شناسایی گیاه. لطفاً دوباره تلاش کنید.",
        )

    finally:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info("[%s] Temporary uploaded image deleted", request_id)
            except OSError:
                logger.exception("[%s] Could not delete temporary uploaded image", request_id)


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
