FROM huahuadan/cs336-assignment1:v1

WORKDIR /app

# 复制依赖配置文件
COPY pyproject.toml uv.lock ./

# 复制项目源代码
COPY cs336-basics cs336_systems tests ./

# 执行 uv sync
RUN uv sync

# 默认启动命令
CMD ["bash"]
