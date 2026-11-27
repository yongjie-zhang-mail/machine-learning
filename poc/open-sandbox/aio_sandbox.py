import asyncio
import os
import sys
import time
from datetime import timedelta

import httpx
from dotenv import load_dotenv
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig
from opensandbox.models.sandboxes import (
    Credential,
    CredentialBinding,
    CredentialProxyConfig,
    NetworkPolicy,
    NetworkRule,
)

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
            # 跨集群/公网接入必须 False
            use_server_proxy=False,
            # 首次拉镜像较慢，务必调大（默认 30s 会超时）                          
            request_timeout=timedelta(seconds=600),    
            # 自签证书环境跳过校验      
            transport=httpx.AsyncHTTPTransport(verify=False) 
        )

    async def create_sandbox(self, with_vault=False, with_renew=False):
        vault_kwargs = {}
        if with_vault:
            model_api_host = os.environ["MODEL_API_HOST"]
            # Credential Vault 依赖出站策略 + credential proxy；默认放行（服务端会给出安全告警），仅命中绑定的请求注入密钥
            vault_kwargs = {
                "network_policy": NetworkPolicy(
                    defaultAction="allow",
                    egress=[NetworkRule(action="allow", target=model_api_host)],
                ),
                "credential_proxy": CredentialProxyConfig(enabled=True),
            }

        sandbox = await Sandbox.create(
            self.image,
            connection_config=self.config,
            # 关键：拉起 code-server / VNC / 浏览器 / terminal 全部服务
            entrypoint=["/opt/application/run.sh"],      
            resource={"cpu": "1", "memory": "2Gi"},
            timeout=timedelta(hours=1),
            ready_timeout=timedelta(seconds=600),
            # 关键：开启端点访问认证
            secure_access=True,                           
            # 交互续期：经 ingress 网关的访问会把过期时间推到 max(now + 1h, 当前过期时间)
            # 当前服务端不支持 lifecycle.renewalPolicy，用 1.x 兼容的 extensions key
            extensions={"access.renew.extend.seconds": "3600"} if with_renew else None,
            **vault_kwargs,
        )
        print("sandbox id:", sandbox.id)
        if with_vault:
            try:
                await self.create_credential_vault(sandbox)
            except Exception:
                await sandbox.kill()
                raise
        return sandbox

    async def create_credential_vault(self, sandbox):
        # 真实密钥只写入 egress sidecar，沙箱内进程不可见
        state = await sandbox.credential_vault.create(
            credentials=[
                Credential(name="model-api-key", source={"value": os.environ["MODEL_API_KEY"]}),
            ],
            bindings=[
                # 模型端点（OpenAI 兼容）：注入 Authorization: Bearer <key>
                CredentialBinding(
                    name="model-api",
                    match={
                        "schemes": ["https"],
                        "hosts": [os.environ["MODEL_API_HOST"]],
                        "methods": ["GET", "POST"],
                        "paths": [os.getenv("MODEL_API_PATH", "/v1/*")],
                    },
                    auth={"type": "bearer", "credential": "model-api-key"},
                ),
            ],
        )
        print("credential vault revision:", state.revision, "bindings:", [b.name for b in state.bindings])
        return state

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

    async def create(self, with_vault=False, with_renew=False):
        sandbox = await self.create_sandbox(with_vault, with_renew)
        return await self.get_endpoint(sandbox.id)


if __name__ == "__main__":
    client = OpenSandboxClient()
    # 用法：python aio_sandbox.py [vault] [renew]  创建 sandbox，可组合参数：
    #         vault  通过 Credential Vault 注入模型端点 API Key
    #         renew  开启交互续期（renew-on-access）
    #       python aio_sandbox.py destroy <id>      销毁 sandbox
    if len(sys.argv) == 3 and sys.argv[1] == "destroy":
        asyncio.run(client.destroy_sandbox(sys.argv[2]))
    else:
        opts = set(sys.argv[1:])
        asyncio.run(client.create(with_vault="vault" in opts, with_renew="renew" in opts))

