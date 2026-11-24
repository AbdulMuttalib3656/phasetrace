FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY benchmark ./benchmark
COPY configs ./configs
COPY frontend ./frontend
COPY docs ./docs
RUN pip install --no-cache-dir .
ENV PHASETRACE_PROVIDER=mock
EXPOSE 8000
CMD ["uvicorn","phasetrace.api:app","--host","0.0.0.0","--port","8000"]
