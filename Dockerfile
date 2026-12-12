# Reproducible closed-loop evaluation of the fine-tuned SmolVLA policy in the SO-101 MuJoCo scene.
# CPU by default (works anywhere, headless via OSMesa). For a GPU, see docs/DOCKER.md.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    HF_HOME=/root/.cache/huggingface \
    SO101_XML=/app/assets/robotstudio_so101/inspection_scene.xml \
    SO101_RESIDUAL=/app/assets/residual_model.pt \
    SO101_START_STATES=/app/assets/start_states.npy

# libosmesa6 + libgl1/libglu1: software OpenGL so MuJoCo can render camera frames without a screen
RUN apt-get update && apt-get install -y --no-install-recommends \
        libosmesa6 libgl1 libglu1-mesa libegl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU build of PyTorch first (the default wheel pulls ~2 GB of CUDA libraries), then the rest.
COPY requirements.txt .
RUN pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY mujoco_inference.py compare_results.py entrypoint.sh ./
COPY assets ./assets
RUN chmod +x entrypoint.sh && mkdir -p /out

VOLUME ["/out"]
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["eval", "--episodes", "3"]
