FROM python:3.12.8-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home app \
 && mkdir /artifacts /weights && chown 10001 /artifacts /weights
WORKDIR /srv
# CPU-only PyTorch, no GPU required
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
COPY requirements.txt .
RUN pip install -r requirements.txt && pip install --no-deps ultralytics==8.4.177
COPY app ./app
USER 10001
ENV DATA_DIR=/data ARTIFACTS_DIR=/artifacts WEIGHTS_DIR=/weights YOLO_CONFIG_DIR=/tmp
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=4 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
ENTRYPOINT ["python", "-m", "app"]
CMD ["serve"]
