FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home --uid 1000 studio && install -d -o studio -g studio /app/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY piguard ./piguard
COPY studio_relay ./studio_relay
COPY data/benchmarks.json data/verified_replays.json ./data/
COPY static ./static
COPY app.py harness2.py verifier_engine.py project_requirements.py project_behavior.py pdf_export.py mcp_codegen.py mcp_runtime.py studio_authority.py ./

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV HOME=/home/studio
USER studio

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
