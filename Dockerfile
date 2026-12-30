# FitNaap for any Docker host (Render, Hugging Face Spaces, ...)
FROM python:3.12-slim-bookworm

# System libraries that OpenCV / MediaPipe need
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2 \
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
# One worker only: photos are kept in this process's memory.
# Long timeout: loading the AI models can take minutes on a small free server.
CMD gunicorn --workers 1 --threads 8 --timeout 900 --bind 0.0.0.0:$PORT app:app
