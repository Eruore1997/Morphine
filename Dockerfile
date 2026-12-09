# Morphcast on a cloud GPU — the "my laptop broke" (or "laptop too weak") backup.
#
#   docker build -t morphcast .
#   docker run --gpus all -p 8081:8081 morphcast
#   # OBS → Media Source → http://<gpu-box>:8081/stream.mjpeg
#
# With a network camera (laptop runs scripts/publish_camera.py):
#   docker run --gpus all -p 8081:8081 morphcast \
#     python3 -m morphcast --headless --source url:http://laptop-ip:8080/stream.mjpeg \
#       --engine rival-rt --output mjpeg

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cu124 \
    && pip3 install --no-cache-dir -r requirements.txt \
       "diffusers>=0.36" transformers accelerate

COPY morphcast ./morphcast
COPY scripts ./scripts

EXPOSE 8081

# Default: pull the camera over the network and serve the transformed stream.
CMD ["python3", "-m", "morphcast", "--headless", \
     "--source", "url:http://host.docker.internal:8080/stream.mjpeg", \
     "--engine", "rival-rt", "--output", "mjpeg", "--mjpeg-port", "8081"]
