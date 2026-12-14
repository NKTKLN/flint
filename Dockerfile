FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY LICENSE.md README.md ./
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache

FROM python:3.13-slim
ENV PATH="/opt/venv/bin:$PATH" MPLBACKEND=Agg
RUN useradd --create-home --uid 10000 flint
COPY --from=builder /opt/venv /opt/venv
WORKDIR /home/flint
COPY examples/regression.py .
USER flint
CMD ["python", "regression.py"]
