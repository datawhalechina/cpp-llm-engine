# vLLM 服务快速体验

用独立 Docker 容器体验 vLLM 的同步与流式响应；它不是教程 C++ 引擎的依赖。启动方式参考 vLLM 官方 [Docker 部署](https://docs.vllm.ai/en/stable/deployment/docker/)与 [OpenAI 兼容服务](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)说明。

## 运行条件

准备 NVIDIA GPU 和兼容驱动，安装 Docker 与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)，并预留镜像与模型下载空间。先检查容器能否访问 GPU：

```bash
nvidia-smi
docker --version
docker run --rm --runtime nvidia --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

## 启动服务

使用官方示例中的公开模型 Qwen3-0.6B，端口绑定到本机 `127.0.0.1`：

```bash
docker run --rm --name cpp-llm-vllm \
  --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 127.0.0.1:8000:8000 \
  --ipc=host \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3-0.6B
```

首次运行会下载镜像和模型。日志显示服务就绪后，在另一个终端发送请求。`latest` 随官方发布变化；重复实验时固定镜像版本、模型 revision 和请求参数。

## 请求与输出

先查看模型，再发送同步请求。本例按 [Qwen 部署说明](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)用 `chat_template_kwargs` 关闭思考输出，以便直接观察短回答：

```bash
curl -sS http://127.0.0.1:8000/v1/models
curl -sS -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句中文介绍推理服务。"}],
    "max_tokens": 128,
    "stream": false,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

同步响应的 `choices[0].message.content` 应有文本。将 `stream` 改为 `true` 后重复请求，终端会收到 `data:` 事件并以 `[DONE]` 结束；`-N` 关闭 curl 输出缓冲，便于逐条观察事件。

体验完成后停止容器：

```bash
docker stop cpp-llm-vllm
```

HTTP/SSE 的原理与 C++ 实现见 [Chapter10](../chapter10_serving/README.md)，vLLM 内部对象与源码见[生产框架对照](../reference/ecosystem/production_frameworks.md#vllm)。本节只观察服务响应；性能比较按 Chapter09 固定负载与环境后另做实验。
