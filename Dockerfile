# 应用镜像（只装运行时依赖，dev 组不进镜像）
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先拷依赖清单，利用 Docker 层缓存
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN python -m pip install --upgrade pip \
    && python -m pip install -e .

# 语料与评测集按需挂载，不打进镜像
VOLUME ["/app/data"]

EXPOSE 8099

# 生产请用进程管理器或编排系统控制 worker 数量
CMD ["uvicorn", "ragkit.api.server:app", "--host", "0.0.0.0", "--port", "8099"]
