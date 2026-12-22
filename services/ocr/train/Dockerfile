FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libgl1 \
    && rm -rf /var/lib/apt/lists/*

# This stage changes only when requirements.txt changes. Docker therefore
# reuses the expensive CUDA/PyTorch/Transformers installation for code edits.
FROM base AS dependencies
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install --prefix=/opt/python --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1 numpy==1.26.4
COPY train/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --prefix=/opt/python -r /tmp/requirements.txt

FROM base AS runtime
COPY --from=dependencies /opt/python/local/ /usr/local/
WORKDIR /train
COPY app ./app
COPY train/train.py train/roi.py train/lines.py ./
ENTRYPOINT ["python3", "/train/train.py"]
