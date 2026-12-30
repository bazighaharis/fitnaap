# FitNaap on Hugging Face Spaces (Docker)
FROM python:3.12-slim

# System libraries that OpenCV / MediaPipe need
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

# Download the MediaPipe pose model once, while building
RUN python -c "import ai.vision"

ENV PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
