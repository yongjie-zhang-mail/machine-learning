# OpenSandbox AIO 沙箱示例

SDK 文档：https://open-sandbox.ai/sdks/python

## 快速开始

要求 Python >= 3.13，依赖 `opensandbox`、`httpx`、`python-dotenv`。

```bash
cp .env.example .env               # 填写以下环境变量
uv sync
uv run aio_sandbox.py              # 创建沙箱并打印带签名的 8080 端点地址
uv run aio_sandbox.py vault        # 同上，并通过 Credential Vault 注入模型端点 API Key
uv run aio_sandbox.py renew        # 同上，并开启交互续期（可与 vault 组合：vault renew）
uv run aio_sandbox.py destroy <id> # 销毁指定沙箱
```

| 环境变量 | 说明 |
|---|---|
| `OPEN_SANDBOX_API_KEY` | OpenSandbox API Key（形如 `osb_xxx`） |
| `OPEN_SANDBOX_DOMAIN` | 服务域名，不带 `https://` 前缀和路径 |
| `OPEN_SANDBOX_IMAGE` | 沙箱使用的 AIO 镜像地址:tag |
| `MODEL_API_HOST` / `MODEL_API_PATH` / `MODEL_API_KEY` | 仅 `vault` 模式需要：模型端点域名、路径匹配（默认 `/v1/*`）、API Key，Bearer 注入 |

## 功能点

| 功能 | 实现 |
|---|---|
| 连接配置 | `ConnectionConfig(domain=f"{DOMAIN}/opensandbox", protocol="https", use_server_proxy=False, request_timeout=600s)` |
| AIO 沙箱 | `entrypoint=["/opt/application/run.sh"]` 拉起 code-server / VNC / 浏览器 / terminal；资源 `1C/2Gi`，`timeout=1h`，`ready_timeout=600s` |
| 端点访问认证 | `secure_access=True` |
| 签名 URL | 直接调用 REST `GET /opensandbox/sandboxes/{id}/endpoints/8080?use_server_proxy=false&expires=<now+7200>`（请求头 `OPEN-SANDBOX-API-KEY`），有效期 2 小时 |
| 销毁沙箱 | `SandboxManager.kill_sandbox(id)` |
| Credential Vault（`vault` 参数） | 见下节 |
| 交互续期（`renew` 参数） | `extensions={"access.renew.extend.seconds": "3600"}`（当前服务端不支持新字段 `lifecycle.renewalPolicy`，升级后可改用 `SandboxLifecycle(renewal_policy=RenewalPolicy(extend_seconds=3600))`）：经 ingress 网关的访问将过期时间推到 `max(now + 1h, 当前过期时间)`，空闲沙箱仍按期回收。需服务端开启 `[renew_intent]` 且 ingress 网关发布续期意图（Redis 队列模式） |

输出示例：

```
sandbox id: <sandbox_id>
credential vault revision: 1 bindings: ['model-api']   # 仅 vault 模式
https://opensandbox.<domain>/<sandbox_id>/8080/<expires_b36>/<signature>/
```

## Credential Vault（模型端点密钥注入）

真实 API Key 只写入 egress sidecar，沙箱内进程、环境变量、文件、日志中都拿不到；沙箱发出的 HTTPS 请求命中绑定时，由 sidecar 动态注入认证头。

| 配置 | 值 |
|---|---|
| 出站策略 | `NetworkPolicy(defaultAction="allow", egress=[allow MODEL_API_HOST])`：默认放行所有出站，未命中绑定的请求原样转发 |
| 代理 | `CredentialProxyConfig(enabled=True)` |
| 凭据 | `model-api-key` = `MODEL_API_KEY` |
| 绑定 `model-api` | `https` + `MODEL_API_HOST` + `GET/POST` + `MODEL_API_PATH`（默认 `/v1/*`）→ 注入 `Authorization: Bearer <MODEL_API_KEY>` |

沙箱内调用时无需携带真实密钥（SDK 强制要求 key 时填任意占位值即可）：

```bash
curl https://<MODEL_API_HOST>/v1/models
```

要求与注意：

- 服务端需配置 `[egress].image` 且 `[egress].mode = "dns+nft"`，否则 Credential Vault 无法启用。
- 出站默认 allow 属于兼容模式，服务端会给出安全告警，官方推荐 `defaultAction="deny"`。
- 开启后所有出站 HTTPS 都经 egress 透明代理，sidecar 异常会导致全部 HTTPS 请求失败。
- 模型端点路径不是 `/v1/...` 时（如 `/compatible-mode/v1/...`）需修改 `MODEL_API_PATH`。
- 密钥写入失败会自动销毁刚创建的沙箱。
- Kubernetes 下 pause/resume 后 vault 为空，需重新写入。

## 注意事项

- 返回的 `endpoint` 不带 `https://` 前缀，浏览器访问时需自行拼接。
- `use_server_proxy=False`：跨集群 / 公网接入时必须关闭服务端代理。
- `request_timeout` 需调大（默认 30s），首次拉取镜像较慢会超时。
- 代码中 `verify=False` 跳过 TLS 校验，仅适用于内网自签证书环境；生产环境应改为指定 CA 证书。
- 创建后不会自动销毁，沙箱在 `timeout`（1 小时，`renew` 模式下有访问则自动顺延）到期后自动回收，或用 `destroy <id>` 手动销毁。
