FROM python:3.15.2-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# PyTorch and Ultralytics (several GB with CUDA) are only installed on request:
#   docker compose build --build-arg INSTALL_MODELS=true vision-service
# or by compose.gpu.yaml. Ultralytics asks for opencv-python, which would replace the
# headless OpenCV of the service (no display libraries in this image), so it is swapped back.
ARG INSTALL_MODELS=false
COPY requirements-models.txt .
RUN if [ "$INSTALL_MODELS" = "true" ]; then \
      pip install --no-cache-dir -r requirements-models.txt \
      && pip uninstall -y opencv-python \
      && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==5.0.0.93; \
    fi

COPY app ./app

RUN useradd --create-home atlas
USER atlas

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
