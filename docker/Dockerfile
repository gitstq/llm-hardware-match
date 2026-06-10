FROM python:3.12-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 复制项目文件
COPY pyproject.toml .
COPY src/ ./src/

# 安装Python依赖
RUN pip install --no-cache-dir -e "."

# 暴露端口
EXPOSE 8080

# 默认启动Web服务
CMD ["llm-match", "web", "--host", "0.0.0.0", "--port", "8080"]
