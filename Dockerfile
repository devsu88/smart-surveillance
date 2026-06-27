FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime

# Prevent interactive prompts during apt installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system libraries required by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv (ultra-fast python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Copy the entire project context
COPY . .

# Sync dependencies using uv. This will automatically read pyproject.toml and uv.lock,
# and create a fast virtual environment within the container.
RUN uv sync

# Default command to run the engine on the sample video
# Note: Since OpenCV requires an X-server to display windows (cv2.imshow),
# to see the output you must run the container with X11 forwarding enabled,
# or modify app.py to run in headless mode (e.g., saving a video file instead).
CMD ["uv", "run", "app.py", "--source", "samples/13039992_640_360_30fps.mp4"]
