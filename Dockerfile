FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pytest -q

EXPOSE 7860
ENV GRADIO_SERVER_NAME="0.0.0.0" GRADIO_SERVER_PORT="7860"
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0')" || exit 1
CMD ["python", "app.py"]
