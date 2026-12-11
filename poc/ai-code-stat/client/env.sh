# Append to ~/.bashrc or ~/.zshrc, then restart VSCode so Qwen Code inherits these vars.
export OTEL_RESOURCE_ATTRIBUTES="user.email=$(git config --global user.email)"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer%20<INGEST_TOKEN>"
