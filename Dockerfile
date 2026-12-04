# CARDORA 채점기 — 클라우드 배포용(항상 켜짐). 가벼운 코어(OpenCV+NumPy+Pillow)만.
# EasyOCR 식별은 포함 안 함(torch가 무거워 비용↑) → 채점(CDR·센터링·항목·진위)은 전부 동작.
FROM python:3.12-slim

# opencv-python-headless 가 런타임에 필요한 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=8000
EXPOSE 8000

CMD ["python", "api.py"]
