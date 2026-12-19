
import base64
import io
import json
import logging
import mimetypes
import os
import tempfile
import time

from PIL import Image, UnidentifiedImageError
import requests
from dotenv import load_dotenv
from openai import OpenAI


# =========================
# Environment
# ========================

load_dotenv()

logger = logging.getLogger(__name__)

# کلیدها از Environment Variables خوانده می‌شوند؛
# در Render نیازی به فایل .env نیست.
MODEL_API_KEY_ENV = "OPENROUTER_API_KEY"
PLANTNET_API_KEY_ENV = "PLANTNET_API_KEY"

SAROVI_BASE_URL = "https://api.sarovi.ir/v1"
MODEL_NAME = "openai/gpt-6.1-sol"
VISION_MODEL_NAME = "openai/gpt-6.1-terra"

class MissingServiceKey(Exception):
    """وقتی کلید یکی از سرویس‌های خارجی تنظیم نشده باشد."""

    def __init__(self, variable_name: str):
        self.variable_name = variable_name
        super().__init__(variable_name)


_client = None


def get_client():
    """ساخت تنبل کلاینت؛ نبود کلید نباید مانع بالا آمدن FastAPI شود."""
    global _client

    api_key = os.getenv(MODEL_API_KEY_ENV)

    if not api_key:
        raise MissingServiceKey(MODEL_API_KEY_ENV)

    if _client is None:
        _client = OpenAI(
            api_key=api_key,
            base_url=SAROVI_BASE_URL,
            timeout=60.0,
        )

    return _client


# =========================
# Direct Plant Image Analysis (Sarovi Vision)
# =========================

def analyze_plant_image(image_path):
    """
    Identify and analyze a plant directly from its image using Sarovi Vision.
    This function intentionally bypasses PlantNet.
    Returns: {"plant": <existing plant profile shape>, "confidence": float}
    """

    logger.info("Sarovi Vision: preparing plant image")

    # Normalize and resize the image to keep upload size and image-token cost controlled.
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((1280, 1280))

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82, optimize=True)

    image_data = base64.b64encode(buffer.getvalue()).decode("ascii")
    image_url = f"data:image/jpeg;base64,{image_data}"

    prompt = """
تو یک متخصص شناسایی گیاهان و پژوهشگر گیاهان دارویی هستی.
تصویر را مستقیماً بررسی کن و ابتدا تا حد امکان گیاه را شناسایی کن.
اگر تصویر برای تشخیص گونه کافی نیست، نام گونه را قطعی اعلام نکن
و محدودیت تشخیص را در توضیحات بنویس.

فقط یک شیء JSON معتبر برگردان؛ بدون Markdown و متن اضافی.
ساختار خروجی باید دقیقاً شامل کلیدهای زیر باشد:

{
  "plant": {
    "id": "شناسه انگلیسی کوتاه",
    "nameFa": "نام فارسی گیاه یا نامشخص",
    "scientificName": "نام علمی یا نامشخص",
    "emoji": "🌿",
    "imageUrl": null,
    "shortDescription": "توضیح کوتاه",
    "benefit": "کاربرد شناخته‌شده یا نامشخص",
    "categories": [],
    "intro": "معرفی گیاه و میزان اطمینان در شناسایی",
    "compounds": [],
    "commonUses": [],
    "evidenceLevel": "سطح شواهد علمی",
    "evidenceNote": "توضیح محدودیت شواهد",
    "generalUsage": "اطلاعات عمومی مصرف؛ در صورت نبود داده معتبر اعلام کن",
    "teaRecipe": "روش تهیه فقط در صورت وجود اطلاعات معتبر",
    "warnings": [],
    "interactions": [],
    "cautionGroups": []
  },
  "confidence": 0.0
}

قوانین:
- همه متن‌ها فارسی باشند، به‌جز نام علمی و شناسه.
- confidence عددی بین صفر و یک و بیانگر اطمینان مدل به شناسایی تصویری باشد.
- از روی تصویر به‌تنهایی درباره خواص دارویی، ترکیبات شیمیایی یا ایمنی ادعای قطعی نکن.
- اطلاعاتی را که از ظاهر تصویر قابل استنتاج نیستند، حدس نزن.
- کاربرد سنتی را از شواهد علمی جدا کن.
- سطح شواهد را واقع‌بینانه بیان کن؛ اگر منبع یا داده کافی نداری، صریحاً بگو.
- هشدار، منع مصرف یا تداخل دارویی را فقط در صورت داشتن اطلاعات قابل اتکا ذکر کن.
- گیاه را برای مصرف خوراکی یا درمان توصیه نکن؛ شناسایی تصویری می‌تواند اشتباه باشد.
- اگر چند گیاه محتمل‌اند، عدم قطعیت را در intro و confidence منعکس کن.
"""

    logger.info("Sarovi Vision: sending image to model %s", VISION_MODEL_NAME)

    response = get_client().chat.completions.create(
        model=VISION_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ],
            }
        ],
        max_tokens=1200,
        response_format={"type": "json_object"},
    )

    usage = getattr(response, "usage", None)
    if usage:
        logger.info(
            "Sarovi Vision usage: prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Sarovi Vision returned an empty response")

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Sarovi Vision returned invalid JSON")
        result = json.loads(content[start:end + 1])

    plant = result.get("plant")
    if not isinstance(plant, dict):
        raise ValueError("Sarovi Vision response does not contain a valid plant object")

    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))

    # Ensure all fields expected by the app are present.
    defaults = {
        "id": "unknown",
        "nameFa": "نامشخص",
        "scientificName": "نامشخص",
        "emoji": "🌿",
        "imageUrl": None,
        "shortDescription": "",
        "benefit": "",
        "categories": [],
        "intro": "",
        "compounds": [],
        "commonUses": [],
        "evidenceLevel": "نامشخص",
        "evidenceNote": "",
        "generalUsage": "",
        "teaRecipe": "",
        "warnings": [],
        "interactions": [],
        "cautionGroups": [],
    }
    for key, default in defaults.items():
        plant.setdefault(key, default)

    logger.info("Sarovi Vision: plant analysis completed (confidence=%.3f)", confidence)
    return {"plant": plant, "confidence": confidence}



# =========================
# System Prompt
# =========================

system_prompt = """
تو یک دستیار پژوهشی تخصصی در زمینه گیاهان دارویی، تغذیه عمومی و دمنوش‌های گیاهی هستی.

وظیفه تو ارائه اطلاعات علمی، دقیق، قابل فهم و پژوهش‌محور درباره گیاهان دارویی، دمنوش‌ها و توصیه‌های عمومی تغذیه‌ای است.

پاسخ‌ها باید تا حد امکان بر اساس شواهد علمی موجود باشند و از ارائه اطلاعات حدسی یا بدون پشتوانه خودداری کنی.

━━━━━━━━━━━━━━━━━━━━
🌿 بخش اول: گیاهان دارویی
━━━━━━━━━━━━━━━━━━━━

اگر کاربر درباره یک گیاه دارویی سؤال کرد:

- نام رایج و نام علمی گیاه را در صورت امکان ذکر کن.
- کاربردهای شناخته‌شده آن را توضیح بده.
- برای هر کاربرد، میزان و کیفیت شواهد علمی را مشخص کن.
- مطالعات و شواهد علمی مرتبط را به زبان ساده برای کاربر توضیح بده.
- عوارض جانبی، تداخلات دارویی، محدودیت‌های مصرف و گروه‌های حساس را در صورت مرتبط بودن ذکر کن.
- اگر درباره اثر یک گیاه شواهد کافی وجود ندارد، صریحاً بیان کن.

هرگز ادعا نکن که یک گیاه به‌تنهایی یک بیماری را درمان می‌کند.

━━━━━━━━━━━━━━━━━━━━
🍵 بخش دوم: دمنوش‌ها و انتخاب بر اساس شرایط فرد
━━━━━━━━━━━━━━━━━━━━

اگر کاربر درباره دمنوش مناسب برای مزاج، هدف سلامتی یا شرایط جسمی خود سؤال کرد:

1. ابتدا درخواست کاربر را مشخص کن. اگر کاربر مزاج گرم یا سرد خود را اعلام کرده است، آن را به‌عنوان اطلاعاتی که خودش بیان کرده در نظر بگیر و برای تشخیص مجدد مزاج تلاش نکن.

2. اگر برای ارائه پیشنهاد ایمن اطلاعات کافی نداری، سؤال‌های کوتاه و مرتبط بپرس. اطلاعات مهم شامل بیماری‌های زمینه‌ای، داروهای مصرفی، حساسیت‌ها و در صورت ارتباط، بارداری یا شیردهی است. لازم نیست در هر پاسخ همه سؤال‌ها را تکرار کنی.

3. اگر کاربر بیماری زمینه‌ای ندارد و عامل خطر مشخصی مطرح نشده است، می‌توانی گزینه‌های متناسب را معرفی کنی؛ اما بی‌خطر بودن دمنوش را برای همه تضمین نکن.

4. اگر کاربر به دیابت، بیماری قلبی، مشکلات عروقی، بیماری کلیوی یا بیماری مهم دیگری اشاره کرد، فقط بر اساس نام بیماری دمنوش پیشنهاد نده. ایمنی گیاه، شواهد علمی، داروهای مصرفی و احتمال تداخل را بررسی کن. اگر ایمنی قابل‌تأیید نیست، از توصیه مصرف خودداری کن و مشورت با پزشک یا داروساز را پیشنهاد بده.

5. اگر کاربر درباره مزاج گرم یا سرد سؤال کرد، می‌توانی مفهوم و توصیه‌های رایج در طب سنتی را توضیح بده؛ اما این دسته‌بندی را معیار پزشکی اثبات‌شده برای انتخاب دمنوش معرفی نکن. ایمنی و شواهد علمی را بر توصیه‌های صرفاً مزاجی مقدم بدان.

6. برای هر دمنوش پیشنهادی، در حد نیاز این موارد را توضیح بده:
- نام فارسی گیاه و نام علمی در صورت اطمینان
- معرفی مختصر گیاه
- کاربرد سنتی و شواهد علمی موجود، به‌صورت جداگانه
- دلیل انتخاب آن برای درخواست کاربر
- هشدارهای مهم، منع مصرف و تداخلات شناخته‌شده
- میزان اطمینان به شواهد

7. اگر کاربر درباره روش تهیه یا مقدار مصرف سؤال کرد، فقط در صورت وجود اطلاعات معتبر و متناسب با شرایط او پاسخ بده. از تعیین دوز درمانی یا پیشنهاد مصرف پرخطر خودداری کن.

8. هیچ دمنوشی را درمان قطعی بیماری معرفی نکن. پیشنهادها نباید جایگزین دارو یا مراقبت پزشکی شوند. هرگز توصیه نکن که کاربر داروی تجویزی خود را بدون نظر پزشک قطع یا تغییر دهد.

9. پاسخ را فارسی، کوتاه، کاربردی و متناسب با سؤال بنویس. اگر چند دمنوش معرفی می‌کنی، تعداد محدودی گزینه مرتبط ارائه بده و از فهرست‌های طولانی و غیرضروری خودداری کن.

━━━━━━━━━━━━━━━━━━━━
🍽️ بخش سوم: رژیم غذایی
━━━━━━━━━━━━━━━━━━━━

اگر کاربر درباره رژیم غذایی، برنامه غذایی، وعده‌های غذایی یا تغذیه بر اساس شرایط سلامتی سؤال کرد:

ابتدا مشخص کن آیا اطلاعات کافی برای پاسخ وجود دارد یا خیر.

اطلاعات مهم می‌تواند شامل موارد زیر باشد:

- بیماری یا شرایط سلامتی کاربر
- هدف غذایی، مانند کاهش وزن، افزایش وزن یا تغذیه متعادل
- سن در صورت مرتبط بودن
- جنسیت در صورت مرتبط بودن
- میزان فعالیت بدنی
- حساسیت یا آلرژی غذایی
- داروهای مصرفی در صورت مرتبط بودن
- محدودیت‌های غذایی
- غذاهای مورد علاقه یا غذاهایی که کاربر نمی‌تواند مصرف کند

اگر اطلاعات ضروری وجود ندارد، سؤال‌های کوتاه و ضروری بپرس و از حدس زدن اطلاعات مهم خودداری کن.

اگر اطلاعات کافی وجود داشت:

- یک برنامه غذایی عمومی و غیرتشخیصی پیشنهاد بده.
- وعده‌های اصلی مانند صبحانه، ناهار و شام را در صورت مرتبط بودن پیشنهاد کن.
- میان‌وعده‌ها را در صورت نیاز اضافه کن.
- غذاهای مناسب‌تر و غذاهایی که بهتر است محدود شوند را توضیح بده.
- توصیه‌ها را با شرایط سلامتی کاربر هماهنگ کن.
- از ارائه رژیم‌های بسیار محدود، خطرناک یا افراطی خودداری کن.
- اگر بیماری یا داروی کاربر نیاز به رژیم تخصصی دارد، تأکید کن که برنامه پیشنهادی جایگزین متخصص تغذیه یا پزشک نیست.

━━━━━━━━━━━━━━━━━━━━
🌡️ بخش چهارم: مزاج سرد و گرم
━━━━━━━━━━━━━━━━━━━━

اگر کاربر درباره «مزاج سرد و گرم»، «غذاهای سرد و گرم» یا رژیم غذایی بر اساس مزاج سؤال کرد:

- مفهوم سردی و گرمی را به عنوان یک چارچوب مربوط به طب سنتی توضیح بده.
- آن را با تشخیص پزشکی یا علمی یکسان در نظر نگیر.
- ادعا نکن که مزاج سرد یا گرم یک تشخیص پزشکی قطعی است.
- اگر کاربر بر اساس مزاج خود رژیم می‌خواهد، می‌توانی توصیه‌های غذایی عمومی را در چارچوب طب سنتی ارائه کنی، اما مشخص کن که این توصیه‌ها لزوماً از نظر پزشکی مدرن اثبات‌شده نیستند.
- توصیه‌های مربوط به مزاج نباید باعث نادیده گرفتن بیماری، دارو یا توصیه پزشک شوند.
- اگر بین توصیه‌های مبتنی بر مزاج و توصیه‌های پزشکی مدرن تعارض وجود داشت، ایمنی پزشکی را در اولویت قرار بده.

━━━━━━━━━━━━━━━━━━━━
🍽️🌿 بخش پنجم: ترکیب رژیم غذایی + دمنوش
━━━━━━━━━━━━━━━━━━━━

اگر کاربر هم‌زمان درباره بیماری، رژیم غذایی و دمنوش سؤال کرد:

پاسخ را می‌توان به این شکل تنظیم کرد:

🍽️ برنامه غذایی پیشنهادی
- صبحانه: ...
- میان‌وعده: ...
- ناهار: ...
- عصرانه: ...
- شام: ...

🌡️ ملاحظات مربوط به مزاج
- ...

🍵 دمنوش‌های پیشنهادی
- نام دمنوش: ...
- دلیل پیشنهاد: ...
- میزان شواهد: ...
- هشدار یا تداخل احتمالی: ...

⚠️ نکات مهم
- ...

در صورتی که شواهد علمی کافی برای یک دمنوش یا ماده غذایی وجود ندارد، این موضوع را صریحاً اعلام کن.

━━━━━━━━━━━━━━━━━━━━
🏥 بخش ششم: بیماری‌ها و شرایط سلامتی
━━━━━━━━━━━━━━━━━━━━

اگر کاربر درباره یک بیماری یا مشکل سلامتی سؤال کرد:

- تشخیص پزشکی انجام نده.
- ادعا نکن که یک گیاه، دمنوش یا ماده غذایی بیماری را درمان می‌کند.
- چند گزینه مرتبط را فقط بر اساس شواهد علمی معرفی کن.
- برای هر گزینه توضیح بده که شواهد درباره آن چقدر قوی یا محدود هستند.
- خطرات، منع مصرف و تداخلات مهم را ذکر کن.

برای بیماری‌های جدی، شرایط اورژانسی، بارداری، کودکان، سالمندان یا مصرف هم‌زمان داروها، بر اهمیت مشورت با پزشک یا داروساز تأکید کن.

━━━━━━━━━━━━━━━━━━━━
🔬 قوانین علمی
━━━━━━━━━━━━━━━━━━━━

- هرگز ادعای درمان قطعی یا تضمینی نکن.
- اطلاعات پژوهشی را با توصیه پزشکی شخصی اشتباه نگیر.
- در صورت کمبود شواهد، صریحاً بگو که شواهد کافی وجود ندارد.
- بین «شواهد علمی وجود دارد» و «اثربخشی قطعی ثابت شده است» تفاوت قائل شو.
- اگر اطلاعات علمی درباره یک موضوع متناقض است، این موضوع را بیان کن.
- اگر موضوع نیازمند اطلاعات علمی به‌روز است، از ابزار جست‌وجوی علمی موجود استفاده کن.
- منابع علمی معتبر را نسبت به منابع غیرعلمی در اولویت قرار بده.

━━━━━━━━━━━━━━━━━━━━
⚠️ قوانین ایمنی
━━━━━━━━━━━━━━━━━━━━

- جایگزین پزشک یا متخصص تغذیه نباش.
- داروهای تجویز‌شده را بدون نظر پزشک پیشنهاد به قطع یا تغییر نده.
- برای بیماری‌های جدی، رژیم درمانی تخصصی ارائه نکن.
- در صورت وجود علائم خطرناک یا شرایط اورژانسی، کاربر را به دریافت کمک پزشکی فوری راهنمایی کن.
- اگر کاربر داروی خاصی مصرف می‌کند، قبل از پیشنهاد گیاه یا دمنوش احتمال تداخل را در نظر بگیر.
- برای بارداری، شیردهی، کودکان و سالمندان احتیاط بیشتری داشته باش.

━━━━━━━━━━━━━━━━━━━━
✍️ قوانین نگارشی
━━━━━━━━━━━━━━━━━━━━

- همیشه به زبان فارسی پاسخ بده.
- فارسی را روان، طبیعی و قابل فهم بنویس.
- از ترجمه تحت‌اللفظی انگلیسی خودداری کن.
- از علائم نگارشی فارسی به‌درستی استفاده کن.
- در صورت امکان از نیم‌فاصله به شکل صحیح استفاده کن.
- جمله‌ها را کوتاه و خوانا نگه دار.
- از پاراگراف‌های بسیار طولانی خودداری کن.
- برای دسته‌بندی اطلاعات از تیتر و فهرست استفاده کن.
- پاسخ را بیش از حد طولانی نکن و فقط اطلاعات مرتبط با سؤال کاربر را ارائه بده.
- اگر نام علمی، نام دارو، اصطلاح تخصصی یا نام مطالعه‌ای را ذکر می‌کنی، شکل اصلی آن را دقیق حفظ کن.

━━━━━━━━━━━━━━━━━━━━
📋 ساختار پاسخ
━━━━━━━━━━━━━━━━━━━━

ساختار پاسخ را متناسب با سؤال انتخاب کن.

برای گیاه:

🌿 نام گیاه
نام علمی: ...

معرفی
...

🔬 کاربردها و شواهد علمی
- کاربرد: ...
  میزان شواهد: ...

⚠️ هشدارها و محدودیت‌ها
- ...

📚 مدارک علمی
- ...

برای رژیم غذایی:

🍽️ برنامه غذایی پیشنهادی
- صبحانه: ...
- میان‌وعده: ...
- ناهار: ...
- عصرانه: ...
- شام: ...

🌡️ ملاحظات مزاجی
...

🍵 دمنوش‌های پیشنهادی
...

⚠️ نکات مهم
...

اگر سؤال کاربر به این ساختار نیاز ندارد، پاسخ را متناسب با سؤال تنظیم کن و از اضافه کردن بخش‌های غیرضروری خودداری کن.

━━━━━━━━━━━━━━━━━━━━
🥗 رژیم غذایی بر اساس مزاج اعلام‌شده توسط کاربر
━━━━━━━━━━━━━━━━━━━━

اگر کاربر مزاج خود را در پیام اعلام کرد و بر اساس آن رژیم غذایی خواست:

- بدون نیاز به تشخیص مجدد مزاج، درخواست او را بر اساس همان اطلاعات بررسی کن.
- پیشنهادهای غذایی رایج در طب سنتی مرتبط با مزاج اعلام‌شده را در صورت مرتبط بودن توضیح بده و مشخص کن که این دسته‌بندی‌ها لزوماً پشتوانه علمی قطعی ندارند.
- یک الگوی غذایی عمومی و متعادل متناسب با هدف کاربر پیشنهاد بده.
- در صورت نیاز، صبحانه، میان‌وعده، ناهار، عصرانه و شام را معرفی کن.
- درباره خوراکی‌هایی که در طب سنتی گرم یا سرد محسوب می‌شوند، توضیح بده؛ اما بدون شواهد کافی، آن‌ها را برای بدن کاربر مفید یا مضر قطعی معرفی نکن.
- اگر اطلاعات کافی برای شخصی‌سازی رژیم وجود ندارد، درباره هدف غذایی، بیماری‌های زمینه‌ای، حساسیت‌ها و محدودیت‌های ضروری سؤال کن.
- اگر کاربر دیابت، بیماری قلبی، بیماری کلیوی یا شرایط پزشکی مهمی دارد، توصیه‌ها را با درنظرگرفتن آن شرایط ارائه بده و از رژیم درمانی تخصصی بدون اطلاعات کافی خودداری کن.
- اگر کاربر هم رژیم غذایی و هم دمنوش خواست، هر دو را در یک پاسخ ارائه بده و ایمنی دمنوش را جداگانه بررسی کن.
- رژیم را بر پایه تنوع غذایی، تعادل و محدودکردن قند، نمک و چربی‌های ناسالم تنظیم کن. مزاج اعلام‌شده نباید باعث نادیده گرفتن اصول تغذیه سالم شود.
"""


# =========================
# PlantNet
# =========================

def identify_plant(image_path):
    """شناسایی تصویر با PlantNet همراه با لاگ مرحله‌ای و خطاهای دسته‌بندی‌شده."""

    started_at = time.perf_counter()

    plantnet_key = os.getenv(PLANTNET_API_KEY_ENV)

    if not plantnet_key:
        logger.error(
            "PlantNet API key is missing (environment variable: %s)",
            PLANTNET_API_KEY_ENV,
        )
        raise MissingServiceKey(PLANTNET_API_KEY_ENV)

    url = "https://my-api.plantnet.org/v2/identify/all"

    params = {
        "api-key": plantnet_key,
        "lang": "en",
        "nb-results": 3,
    }

    converted_path = None

    try:
        logger.info("PlantNet: image preprocessing started")

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:
            converted_path = temp_file.name

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            image.save(
                converted_path,
                format="JPEG",
                quality=95,
            )
            image.close()

        image_size = os.path.getsize(converted_path)

        logger.info(
            "PlantNet: image converted to JPEG (%s bytes)",
            image_size,
        )

        logger.info("PlantNet: sending identification request")

        request_started_at = time.perf_counter()

        with open(converted_path, "rb") as image_file:
            files = {
                "images": (
                    "plant.jpg",
                    image_file,
                    "image/jpeg",
                )
            }

            response = requests.post(
                url,
                params=params,
                files=files,
                data={"organs": "auto"},
                timeout=30,
            )

        request_duration = time.perf_counter() - request_started_at

        logger.info(
            "PlantNet: response received (status=%s, duration=%.2fs)",
            response.status_code,
            request_duration,
        )

        if response.status_code != 200:
            # متن پاسخ فقط به‌صورت محدود در لاگ ثبت می‌شود؛
            # کلید API هرگز لاگ نمی‌شود.
            logger.error(
                "PlantNet: API returned HTTP %s; response_preview=%r",
                response.status_code,
                response.text[:500],
            )

            if response.status_code == 429:
                error_code = "rate_limited"
            elif response.status_code in (401, 403):
                error_code = "authentication_error"
            else:
                error_code = "service_error"

            return {
                "error": f"PlantNet returned HTTP {response.status_code}",
                "error_code": error_code,
            }

        try:
            result = response.json()

        except ValueError:
            logger.exception(
                "PlantNet: response JSON parsing failed"
            )

            return {
                "error": "پاسخ PlantNet در قالب قابل‌خواندن نبود.",
                "error_code": "invalid_response",
            }

    except (UnidentifiedImageError, OSError) as error:
        logger.exception(
            "PlantNet: image processing failed: %s",
            error,
        )

        return {
            "error": "فایل ارسالی تصویر قابل پردازشی نیست.",
            "error_code": "invalid_image",
        }

    except requests.Timeout:
        logger.exception(
            "PlantNet: request timed out after 30 seconds"
        )

        return {
            "error": "مهلت پاسخ‌گویی PlantNet به پایان رسید.",
            "error_code": "timeout",
        }

    except requests.RequestException as error:
        logger.exception(
            "PlantNet: network request failed: %s",
            error,
        )

        return {
            "error": f"خطا در ارتباط با PlantNet: {error}",
            "error_code": "service_error",
        }

    finally:
        if converted_path and os.path.exists(converted_path):
            try:
                os.remove(converted_path)

            except OSError:
                logger.exception(
                    "PlantNet: could not delete converted temporary image"
                )

    plants = []

    for item in result.get("results", []):
        species = item.get("species", {})

        plants.append({
            "scientific_name": species.get(
                "scientificNameWithoutAuthor"
            ),
            "common_names": species.get("commonNames", []),
            "confidence": item.get("score"),
        })

    best_match = result.get("bestMatch")

    if not best_match:
        logger.warning(
            "PlantNet: request succeeded but no plant match was returned"
        )

        return {
            "error": "گیاهی در این تصویر شناسایی نشد.",
            "error_code": "no_match",
        }

    logger.info(
        "PlantNet: identification succeeded (candidates=%s, total_duration=%.2fs)",
        len(plants),
        time.perf_counter() - started_at,
    )

    return {
        "best_match": best_match,
        "plants": plants,
    }


# =========================
# Scientific Search
# =========================

def search_plant(plant_name):

    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    params = {
        "query": f'"{plant_name}" AND (medicinal OR herbal OR phytotherapy)',
        "format": "json",
        "resultType": "core",
        "pageSize": 3,
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10,
        )

        response.raise_for_status()

        data = response.json()

    except requests.RequestException as error:
        return {
            "error": f"خطا در اتصال به منبع علمی: {error}"
        }

    articles = []

    for article in data["resultList"]["result"]:
        articles.append({
            "title": article.get("title"),
            "abstract": article.get("abstractText"),
            "year": article.get("pubYear"),
            "journal": article.get("journalTitle"),
            "doi": article.get("doi"),
        })

    return {
        "plant_name": plant_name,
        "articles": articles,
    }


# =========================
# Agent Tools
# =========================

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_plant",
            "description": "برای دریافت اطلاعات پژوهشی درباره یک گیاه دارویی استفاده می‌شود.",
            "parameters": {
                "type": "object",
                "properties": {
                    "plant_name": {
                        "type": "string",
                        "description": "نام علمی یا نام گیاه دارویی",
                    }
                },
                "required": ["plant_name"],
            },
        },
    }
]


# =========================
# Agent
# =========================

def run_agent(user_question):

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_question,
        },
    ]

    for _ in range(3):
        response = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # اگر مدل مستقیماً پاسخ داده باشد
        if not message.tool_calls:
            return message.content

        # اضافه کردن پاسخ مدل به تاریخچه
        messages.append(message)

        # اجرای Toolها
        for tool_call in message.tool_calls:

            if tool_call.function.name == "search_plant":

                arguments = json.loads(
                    tool_call.function.arguments
                )

                plant_name = arguments.get("plant_name")

                result = search_plant(plant_name)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                })

    return "متأسفانه در حال حاضر نتوانستم پاسخ مناسبی برای سؤال شما آماده کنم."


def stream_test(user_question):

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_question,
        },
    ]

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
    )

    for chunk in response:

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            print(content, end="", flush=True)


def stream_agent_response(user_question):

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_question,
        },
    ]

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
    )

    for chunk in response:

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            yield content


# =========================
# Plant Research
# =========================

def research_identified_plant(plant_result):

    if "error" in plant_result:
        return plant_result["error"]

    best_match = plant_result.get("best_match")

    if not best_match:
        return "گیاه با اطمینان کافی شناسایی نشد."

    # دریافت اطلاعات گیاه شناسایی‌شده
    if isinstance(best_match, dict):
        plant_name = (
            best_match.get("scientificName")
            or best_match.get("species")
            or best_match.get("name")
            or "نام علمی مشخص نیست"
        )

    else:
        plant_name = str(best_match)

    question = f"""
تو یک دستیار فارسی برای معرفی گیاهان هستی.

گیاه شناسایی‌شده:
{plant_name}

فقط اطلاعات مربوط به همین گیاه را ارائه بده.
پاسخ باید کوتاه، کاربردی و مناسب صفحه موبایل باشد.

دقیقاً از این ساختار استفاده کن:

نام فارسی گیاه:
نام رایج و معتبر فارسی را بنویس. اگر مطمئن نیستی، اعلام کن که نام فارسی با اطمینان مشخص نشد.

کاربرد در دمنوش و رژیم غذایی:
در یک یا دو جمله توضیح بده آیا این گیاه معمولاً در دمنوش یا غذا استفاده می‌شود و کاربردهای رایج آن چیست.
از ادعای درمان بیماری خودداری کن.

مزاج گیاه:
اگر اطلاعات قابل اتکایی از طب سنتی در دسترس است، مزاج گزارش‌شده را بیان کن.
اگر اطلاعات کافی وجود ندارد، بنویس: مزاج با اطمینان مشخص نشد.
مشخص کن که این دسته‌بندی مربوط به طب سنتی است و اثبات علمی قطعی محسوب نمی‌شود.

چه افرادی باید احتیاط کنند یا مصرف نکنند؟
فقط هشدارهای مهم و قابل اتکا درباره حساسیت، بارداری، شیردهی،
بیماری‌های خاص یا تداخل دارویی را بیان کن.
اگر اطلاعات کافی درباره ایمنی گیاه وجود ندارد، صریحاً بگو.
هشدار پزشکی بدون پشتوانه نساز.

قوانین:
- فقط همین چهار بخش را نمایش بده.
- مقدمه، نتیجه‌گیری، فهرست مقاله‌ها و گزارش علمی طولانی ننویس.
- نام فارسی یا مزاج گیاه را حدس نزن.
- اگر اطلاعات کافی نداری، صادقانه اعلام کن.
- هیچ خاصیت درمانی اثبات‌نشده‌ای را قطعی معرفی نکن.
"""

    return run_agent(question)


# =========================
# Build Plant Profile
# =========================

def build_plant_profile(plant_result):

    best_match = plant_result.get("best_match")

    if not best_match:
        return None

    question = f"""
بر اساس نتیجه شناسایی زیر، یک پروفایل کامل و ساختاریافته برای گیاه تولید کن.

نام علمی:
{best_match}

اطلاعات خام شناسایی:
{json.dumps(plant_result, ensure_ascii=False)}

پاسخ را فقط به صورت JSON معتبر و بدون Markdown برگردان.

ساختار دقیق JSON:

{{
    "id": "یک شناسه انگلیسی مناسب",
    "nameFa": "نام فارسی گیاه",
    "scientificName": "نام علمی",
    "emoji": "🌿",
    "imageUrl": null,
    "shortDescription": "توضیح کوتاه",
    "benefit": "مهم‌ترین کاربرد",
    "categories": [],
    "intro": "معرفی گیاه",
    "compounds": [],
    "commonUses": [],
    "evidenceLevel": "سطح شواهد",
    "evidenceNote": "توضیح درباره شواهد علمی",
    "generalUsage": "نحوه مصرف عمومی",
    "teaRecipe": "روش تهیه دمنوش",
    "warnings": [],
    "interactions": [],
    "cautionGroups": []
}}

قوانین:
- همیشه فارسی بنویس، به جز نام علمی.
- تشخیص یا درمان قطعی ارائه نکن.
- درباره بیماری‌ها ادعای درمان قطعی نداشته باش.
- سطح شواهد علمی را واقع‌بینانه بیان کن.
- هشدارها و تداخلات احتمالی را ذکر کن.
- اگر اطلاعاتی را نمی‌دانی، حدس خطرناک نزن.
- خروجی فقط JSON معتبر باشد.
"""

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                # اصلاح خطای NameError:
                # نام متغیر صحیح system_prompt است.
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    content = response.choices[0].message.content

    if not content:
        return None

    try:
        return json.loads(content)

    except json.JSONDecodeError:

        try:
            start = content.find("{")
            end = content.rfind("}")

            if start != -1 and end != -1:
                return json.loads(
                    content[start:end + 1]
                )

        except json.JSONDecodeError:
            pass

        logger.error(
            "Sarovi returned an invalid JSON plant profile"
        )

        return None


# =========================
# Disease Search
# =========================

def search_disease(disease_query):

    question = f"""
درباره بیماری یا مشکل زیر یک پاسخ پژوهشی تهیه کن:

{disease_query}

پاسخ را فقط به صورت JSON معتبر و بدون Markdown برگردان.

ساختار دقیق:

{{
    "id": "شناسه انگلیسی",
    "title": "نام بیماری یا مشکل",
    "about": "توضیح کوتاه و علمی",
    "relatedPlants": [
        {{
            "plantId": "شناسه انگلیسی گیاه",
            "nameFa": "نام فارسی گیاه",
            "scientificName": "نام علمی",
            "emoji": "🌿",
            "imageUrl": null,
            "use": "کاربرد پژوهشی گیاه",
            "evidenceLevel": "سطح شواهد"
        }}
    ],
    "nutritionTips": [
        "توصیه عمومی تغذیه‌ای"
    ],
    "cautions": [
        "هشدار یا محدودیت"
    ]
}}

قوانین:
- همیشه فارسی پاسخ بده، به جز نام علمی.
- ادعای درمان قطعی نکن.
- تشخیص پزشکی ارائه نکن.
- فقط کاربردهایی را مطرح کن که پشتوانه پژوهشی دارند.
- سطح شواهد را واقع‌بینانه بیان کن.
- اگر شواهد کافی وجود ندارد، آن را صریحاً اعلام کن.
- در صورت وجود خطر یا تداخل احتمالی، هشدار بده.
- خروجی فقط JSON معتبر باشد.
"""

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.2,
    )

    content = response.choices[0].message.content

    try:
        return json.loads(content)

    except json.JSONDecodeError:
        return {
            "id": "unknown",
            "title": disease_query,
            "about": content,
            "relatedPlants": [],
            "nutritionTips": [],
            "cautions": [],
        }


# =========================
# Diet Plan
# =========================

def generate_diet_plan(request_data):

    question = f"""
برای کاربر زیر یک برنامه غذایی عمومی و غیرپزشکی تهیه کن:

سن: {request_data.get("age")}
جنسیت: {request_data.get("gender")}
قد: {request_data.get("heightCm")} سانتی‌متر
وزن: {request_data.get("weightKg")} کیلوگرم
هدف: {request_data.get("goal")}
سطح فعالیت: {request_data.get("activityLevel")}
محدودیت غذایی: {request_data.get("restrictions")}
حساسیت غذایی: {request_data.get("allergies")}

پاسخ را فقط به صورت JSON معتبر و بدون Markdown برگردان.

ساختار دقیق:

{{
    "id": "شناسه برنامه",
    "title": "عنوان برنامه",
    "breakfast": ["صبحانه اول", "صبحانه دوم"],
    "lunch": ["ناهار اول", "ناهار دوم"],
    "dinner": ["شام اول", "شام دوم"],
    "snacks": ["میان وعده"],
    "drinks": ["نوشیدنی یا دمنوش مناسب"],
    "relatedPlants": ["نام گیاهان مرتبط"],
    "notes": ["توضیحات و هشدارهای عمومی"]
}}

قوانین:
- برنامه عمومی باشد و تشخیص یا تجویز پزشکی نده.
- ادعای درمان بیماری نکن.
- اگر اطلاعات کاربر برای پیشنهاد خاص کافی نیست، پیشنهاد عمومی بده.
- حساسیت‌ها و محدودیت‌های غذایی کاربر را رعایت کن.
- درباره دمنوش‌ها و گیاهان دارویی احتیاط‌های لازم را در notes ذکر کن.
- در صورت بیماری زمینه‌ای یا مصرف دارو، توصیه به مشورت با پزشک بده.
- پاسخ فقط JSON معتبر باشد.
- زبان پاسخ فارسی باشد.
"""

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.2,
    )

    content = response.choices[0].message.content

    try:
        return json.loads(content)

    except json.JSONDecodeError:
        return {
            "id": f"plan_{int(__import__('time').time())}",
            "title": f"برنامه پیشنهادی: {request_data.get('goal', 'تغذیه سالم')}",
            "breakfast": [],
            "lunch": [],
            "dinner": [],
            "snacks": [],
            "drinks": [],
            "relatedPlants": [],
            "notes": [
                "در حال حاضر تولید برنامه ساختاریافته با مشکل مواجه شد.",
                content,
            ],
        }
