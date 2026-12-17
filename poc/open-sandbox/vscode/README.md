# 在线 IDE





在线 IDE: 

```Bash

# open sandbox - samples - vscode
https://open-sandbox.ai/examples/vscode
https://github.com/opensandbox-group/OpenSandbox/tree/main/examples/vscode

# code-server
https://github.com/coder/code-server

```





```Bash

# open sandbox 启动 qwen-code
https://github.com/opensandbox-group/OpenSandbox/blob/main/docs/examples/qwen-code.md


```



---



打镜像：

```Bash

# pull vscode image
# docker pull sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/vscode:latest

# Or build locally: 
cd poc/open-sandbox/vscode
docker build -t opensandbox/vscode:latest . 

```



跑容器：

```Bash

docker rm -f vscode
docker run -d --name vscode -p 8443:8443 \
  opensandbox/vscode:latest \
  code-server --bind-addr 0.0.0.0:8443 --auth none /workspace

docker logs -f vscode   # 确认已开始监听

```



---



推送镜像：

```Bash

# LOCAL_IMAGE_ID="$(
#  docker image inspect registry-sy.xcloud.lenovo.com/vetra/opensandbox/vscode:20261216-1756 --format '{{.Id}}'
# )"
# echo "$LOCAL_IMAGE_ID"

# docker rmi registry-sy.xcloud.lenovo.com/vetra/opensandbox/vscode:20261216-1756

# Docker 推送命令
# 在项目中标记镜像：
# docker tag SOURCE_IMAGE[:TAG] registry-sy.xcloud.lenovo.com/vetra/REPOSITORY[:TAG]
docker tag opensandbox/vscode:latest registry-sy.xcloud.lenovo.com/vetra/vscode:20261216-1756

# 登录 docker hub
docker login registry-sy.xcloud.lenovo.com

# 推送镜像到当前项目：
# docker push registry-sy.xcloud.lenovo.com/vetra/REPOSITORY[:TAG]
docker push registry-sy.xcloud.lenovo.com/vetra/vscode:20261216-1756

# pull 镜像
docker pull registry-sy.xcloud.lenovo.com/vetra/vscode:20261216-1756

```



---



Dokcer 常用操作：

```Bash

# 查看镜像
docker images

# 构建镜像
# docker build -t fastapi-app:1.0 .
docker build -t fastapi-app .
# 导出镜像
docker save -o xxx.tar image-name

# 删除镜像
docker rmi fastapi-app
*# 强制删除单个镜像*
docker rmi -f af7ad0e9faae

# 查看容器
docker ps
docker ps -a

# 运行容器
# --name fifa_container，为容器指定名称，将容器命名为 fifa_container，便于后续管理（如启动、停止、查看日志）
# --restart always，设置容器的重启策略，除非容器被手动停止，否则无论因何原因退出，Docker 守护进程都会自动重启它
# -d是 --detach的简写，它的作用是让容器在后台运行​（守护模式）
# docker run -p 8000:8000 fastapi-app
# docker run -d -p 8000:8000 fastapi-app:1.0
# docker run -d --name fastapi-app-container --restart always -p 8000:8000 fastapi-app
docker run -d --name fastapi-app-container -p 8000:8000 fastapi-app

# 进入容器
# 进入一个名为 festive_moser 的容器的 Bash Shell
docker exec -it fastapi-app-container /bin/bash
# 如果容器没有 Bash（如 Alpine 镜像），使用 Sh
docker exec -it fastapi-app-container /bin/sh
cd /app
# 查看日志
tail -f fastapi_server.log

# 停止容器
*# 通过容器名称停止*
docker stop fastapi-app-container
*# 通过容器名称强制停止*
docker kill fastapi-app-container

# 重新启动已停止的容器
# 查看已停止的容器
docker ps -a
*# 使用容器名称启动*
docker start fastapi-app-container
# -a(或 --attach)​：附加到容器的标准输出和错误输出，这意味着你将在当前终端看到容器启动时的输出信息。
# -i(或 --interactive)​：保持标准输入打开，允许你与容器进行交互（通常与 -a一起使用）。
docker start -a -i fastapi-app-container
docker start -a fastapi-app-container
# 验证启动结果
docker ps

# 删除容器
*# 通过容器名称删除*
docker rm fastapi-app-container


```





---





