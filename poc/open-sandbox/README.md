# OpenSandbox AIO 沙箱示例

SDK 文档：https://open-sandbox.ai/sdks/python

## 快速开始

要求 Python >= 3.13，依赖 `opensandbox`、`httpx`、`python-dotenv`。

```bash
cp .env.example .env   # 填写以下环境变量
uv sync
uv run main.py         # 创建沙箱并打印带签名的 8080 端点地址
```

| 环境变量 | 说明 |
|---|---|
| `OPEN_SANDBOX_API_KEY` | OpenSandbox API Key（形如 `osb_xxx`） |
| `OPEN_SANDBOX_DOMAIN` | 服务域名，不带 `https://` 前缀和路径 |
| `OPEN_SANDBOX_IMAGE` | 沙箱使用的 AIO 镜像地址:tag |

## 功能点

| 功能 | 实现 |
|---|---|
| 连接配置 | `ConnectionConfig(domain=f"{DOMAIN}/opensandbox", protocol="https", use_server_proxy=False, request_timeout=600s)` |
| AIO 沙箱 | `entrypoint=["/opt/application/run.sh"]` 拉起 code-server / VNC / 浏览器 / terminal；资源 `2C/4Gi`，`timeout=1h`，`ready_timeout=600s` |
| 端点访问认证 | `secure_access=True` |
| 签名 URL | 直接调用 REST `GET /opensandbox/sandboxes/{id}/endpoints/8080?use_server_proxy=false&expires=<now+7200>`（请求头 `OPEN-SANDBOX-API-KEY`），有效期 2 小时 |

输出示例：

```
sandbox id: <sandbox_id>
opensandbox.<domain>/<sandbox_id>/8080/<expires_b36>/<signature>
```

## 注意事项

- 返回的 `endpoint` 不带 `https://` 前缀，浏览器访问时需自行拼接。
- `use_server_proxy=False`：跨集群 / 公网接入时必须关闭服务端代理。
- `request_timeout` 需调大（默认 30s），首次拉取镜像较慢会超时。
- 代码中 `verify=False` 跳过 TLS 校验，仅适用于内网自签证书环境；生产环境应改为指定 CA 证书。
- 脚本不会销毁沙箱，沙箱在 `timeout`（1 小时）到期后自动回收。
