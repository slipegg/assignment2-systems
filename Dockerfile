FROM huahuadan/cs336-assignment2:v1

WORKDIR /app

# 复制依赖配置文件
COPY pyproject.toml uv.lock ./

# 复制项目源代码
COPY cs336-basics cs336_systems tests ./

# 执行 uv sync
RUN uv sync

# 安装nsys
# COPY nsys.deb /tmp
RUN curl -L -o /tmp/nsys.deb "https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2025_5/NsightSystems-linux-cli-public-2025.5.1.121-3638078.deb" \
 &&dpkg -i /tmp/nsys.deb \
 && rm -f /tmp/nsys.deb

# 默认启动命令
CMD ["bash"]
