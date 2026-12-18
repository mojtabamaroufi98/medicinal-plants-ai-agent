import os
import uuid
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool


# تنظیمات لاگ
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# تعریف برنامه FastAPI
app = FastAPI(
    title="Medicinal Plant AI Agent API",
    version="1.0.0"
)


# شناسایی گیاه از تصویر
@app.post("/api/identify")
async def identify_plant_endpoint(
    image: UploadFile = File(...)
):
    file_path = f"/tmp/{uuid.uuid4()}.jpg"

    try:
        logger.info("Plant identification started")

        # بررسی فایل
        contents = await image.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="تصویر ارسالی خالی است."
            )

        # محدودیت حجم تصویر: 10 مگابایت
        max_size = 10 * 1024 * 1024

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

        if not identification:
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

    except HTTPException:
        raise

    except Exception as e:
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
