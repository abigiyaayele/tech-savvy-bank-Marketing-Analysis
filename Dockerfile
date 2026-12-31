FROM python:3.13-slim

RUN pip install --no-cache-dir "uv>=0.9,<1"
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src src
COPY .streamlit .streamlit
COPY reports reports
COPY notebooks/archive notebooks/archive
RUN uv sync --locked --no-dev --no-editable && mkdir data models \
    && useradd --create-home app && chown -R app data models reports
USER app

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/bankmkt/dashboard.py", "--server.address=0.0.0.0", "--server.headless=true"]
