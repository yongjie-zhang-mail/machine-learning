import asyncio
import os
import time
from datetime import timedelta

import httpx
from dotenv import load_dotenv
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

load_dotenv()

API_KEY = os.environ["OPEN_SANDBOX_API_KEY"]
DOMAIN = os.environ["OPEN_SANDBOX_DOMAIN"]
IMAGE = os.environ["OPEN_SANDBOX_IMAGE"]

config = ConnectionConfig(
    domain=f"{DOMAIN}/opensandbox",
    api_key=API_KEY,
    protocol="https",
    use_server_proxy=False,                          # 跨集群/公网接入必须 False
    request_timeout=timedelta(seconds=600),          # 首次拉镜像较慢，务必调大（默认 30s 会超时）
    transport=httpx.AsyncHTTPTransport(verify=False) # 自签证书环境跳过校验
)

async def main():
    sandbox = await Sandbox.create(
        IMAGE,
        connection_config=config,
        entrypoint=["/opt/application/run.sh"],      # 关键：拉起 code-server / VNC / 浏览器 / terminal 全部服务
        resource={"cpu": "2", "memory": "4Gi"},
        timeout=timedelta(hours=1),
        ready_timeout=timedelta(seconds=600),
        secure_access=True,                           # 关键：开启端点访问认证
    )
    print("sandbox id:", sandbox.id)

    async with httpx.AsyncClient(verify=False) as c:
        r = await c.get(
            f"https://{DOMAIN}/opensandbox/sandboxes/{sandbox.id}/endpoints/8080",
            params={"use_server_proxy": "false", "expires": int(time.time()) + 7200},  # 2 小时有效
            headers={"OPEN-SANDBOX-API-KEY": API_KEY},
        )
        r.raise_for_status()
        ep = r.json()
        # 形如：opensandbox.t-sy-in.earth.xcloud.domain.com/<sid>/8080/<expires_b36>/<signature>
        # 注意：endpoint 不带 https:// 前缀，浏览器使用时需自行拼接协议头
        print(ep["endpoint"])


if __name__ == "__main__":
    asyncio.run(main())

