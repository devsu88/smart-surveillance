FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# The detector backend (torch) is an extra: choose torchvision or rtdetr.
RUN uv sync --frozen --no-dev --extra rtdetr

# Headless: read a video, write the annotated video. Example:
#   docker run --gpus all -v "$PWD/videos:/data" smart-surveillance --source /data/in.mp4 --output /data/out.mp4
ENTRYPOINT ["uv", "run", "--no-sync", "smart-surveillance"]
