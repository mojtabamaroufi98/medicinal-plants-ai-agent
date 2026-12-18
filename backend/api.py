import os
import uuid
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)


@app.post("/api/identify")
async def identify_plant_endpoint(
    image: UploadFile = File(...)
):
    file_path = f"/tmp/{uuid.uuid4()}.jpg"

    try:
        logger.info("Plant identification started")

        contents = await image.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="تصویر ارسالی خالی است."
            )

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="حجم تصویر بیش از حد مجاز است."
            )

        logger.info(
            f"Image received: {len(contents)} bytes"
        )

        with open(file_path, "wb") as file:
            file.write(contents)

        logger.info("Calling identify_plant")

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

        plant = await run_in_threadpool(
            build_plant_profile,
            identification
        )

        if plant is None:
            raise HTTPException(
                status_code=502,
                detail="اطلاعات کافی برای ساخت پروفایل گیاه دریافت نشد."
            )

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
            detail=str(e)
        )

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)
