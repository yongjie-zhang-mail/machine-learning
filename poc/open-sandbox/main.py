import asyncio
import os
import sys
import time
from datetime import timedelta

import httpx
from dotenv import load_dotenv
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig

load_dotenv()

class OpenSandboxClient:
    def __init__(self):
        self.api_key = os.environ["OPEN_SANDBOX_API_KEY"]
        self.domain = os.environ["OPEN_SANDBOX_DOMAIN"]
        self.image = os.environ["OPEN_SANDBOX_IMAGE"]

        self.config = ConnectionConfig(
            domain=f"{self.domain}/opensandbox",
            api_key=self.api_key,
            protocol="https",
            use_server_proxy=False,                          # 跨集群/公网接入必须 False
            request_timeout=timedelta(seconds=600),          # 首次拉镜像较慢，务必调大（默认 30s 会超时）
            transport=httpx.AsyncHTTPTransport(verify=False) # 自签证书环境跳过校验
        )

    async def create_sandbox(self):
        sandbox = await Sandbox.create(
            self.image,
            connection_config=self.config,
            entrypoint=["/opt/application/run.sh"],      # 关键：拉起 code-server / VNC / 浏览器 / terminal 全部服务
            resource={"cpu": "1", "memory": "2Gi"},
            timeout=timedelta(hours=1),
            ready_timeout=timedelta(seconds=600),
            secure_access=True,                           # 关键：开启端点访问认证
        )
        print("sandbox id:", sandbox.id)
        return sandbox

    async def get_endpoint(self, sandbox_id, port=8080):
        async with httpx.AsyncClient(verify=False) as c:
            r = await c.get(
                f"https://{self.domain}/opensandbox/sandboxes/{sandbox_id}/endpoints/{port}",
                params={"use_server_proxy": "false", "expires": int(time.time()) + 7200},  # 2 小时有效
                headers={"OPEN-SANDBOX-API-KEY": self.api_key},
            )
            r.raise_for_status()
            ep = r.json()
            # 形如：opensandbox.t-sy-in.earth.xcloud.domain.com/<sid>/8080/<expires_b36>/<signature>
            # endpoint 不带协议头和末尾 /，需自行拼接
            url = f"https://{ep['endpoint'].rstrip('/')}/"
            print(url)
            return url

    async def destroy_sandbox(self, sandbox_id):
        manager = await SandboxManager.create(connection_config=self.config)
        try:
            await manager.kill_sandbox(sandbox_id)
            print("sandbox destroyed:", sandbox_id)
        finally:
            await manager.close()

    async def create(self):
        sandbox = await self.create_sandbox()
        return await self.get_endpoint(sandbox.id)


if __name__ == "__main__":
    client = OpenSandboxClient()
    # 用法：python main.py               创建 sandbox
    #       python main.py destroy <id>  销毁 sandbox
    if len(sys.argv) == 3 and sys.argv[1] == "destroy":
        asyncio.run(client.destroy_sandbox(sys.argv[2]))
    else:
        asyncio.run(client.create())

