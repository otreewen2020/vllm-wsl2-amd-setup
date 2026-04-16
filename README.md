# AMD AI MAX 395 + WSL2 + vLLM 安装配置指南

## 环境概述

- **GPU**: AMD Ryzen AI MAX+ 395 (gfx1151 / Radeon 8060S)
- **操作系统**: Ubuntu 24.04 (WSL2)
- **ROCm**: 7.2.0
- **vLLM**: 0.12.0+rocm720
- **Python**: 3.12

## 系统要求

### Windows 端配置

1. 安装 **AMD Adrenalin 26.1.1+** 显卡驱动
2. 编辑 `C:\Users\你的用户名\.wslconfig`:

```ini
[wsl2]
memory=64GB
processors=16
swap=16GB
```

3. 重启 WSL:

```powershell
wsl --shutdown
wsl -d Ubuntu
```

### 验证 WSL 内存

```bash
cat /proc/meminfo | grep MemTotal
# 应显示约 64GB
```

## 安装步骤

### 1. 安装 ROCm 7.2.0

```bash
# 下载 amdgpu-install
wget https://repo.radeon.com/amdgpu-install/7.2/ubuntu/noble/amdgpu-install_7.2.70200-1_all.deb
sudo apt install ./amdgpu-install_7.2.70200-1_all.deb

# 安装 ROCm (使用 WSL usecase)
sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms
```

### 2. 编译安装 librocdxg (WSL2 GPU 直通)

```bash
# 安装编译工具
sudo apt update && sudo apt install -y cmake build-essential

# 克隆 librocdxg
export CI=true GIT_TERMINAL_PROMPT=0
cd /home/i
git clone https://github.com/ROCm/librocdxg.git
cd librocdxg

# 查找 Windows SDK 路径
WIN_SDK='/mnt/c/Program Files (x86)/Windows Kits/10/Include/10.0.22621.0/'

# 编译安装
mkdir -p build && cd build
cmake .. -DWIN_SDK="${WIN_SDK}/shared"
make -j$(nproc)
sudo make install
```

### 3. 安装 flash-attention

```bash
cd /home/i
git clone https://github.com/ROCm/flash-attention.git
cd flash-attention
git checkout v2.7.3-cktile

export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
python setup.py install
```

### 4. 克隆并安装 vLLM v0.12.0

```bash
cd /home/i
git clone -b v0.12.0 https://github.com/vllm-project/vllm.git
cd vllm

# 升级 packaging
pip install --upgrade packaging --ignore-installed

# 安装 ROCm 依赖
pip install -r requirements/rocm.txt

# 设置 ROCm 架构
export PYTORCH_ROCM_ARCH="gfx1151"

# 编译安装
python setup.py install
```

### 5. 安装兼容的 amdsmi

```bash
pip install amdsmi==7.0.2
```

## 环境变量配置

将以下内容添加到 `~/.bashrc`:

```bash
# vLLM ROCm configuration
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:$LD_LIBRARY_PATH
export PYTORCH_ROCM_ARCH="gfx1151"
export ROCM_ARCHITECTURE=gfx1151
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://hf-mirror.com
```

使配置生效:

```bash
source ~/.bashrc
```

## WSL2 特殊补丁

> **注意**: 当前版本的 vLLM 0.12.0 在 WSL2 环境下存在平台检测问题，需要手动打补丁。

### 补丁 1: platforms/__init__.py

找到 vLLM 安装目录下的 `vllm/platforms/__init__.py`，修改 `rocm_platform_plugin()` 函数:

```python
def rocm_platform_plugin() -> str | None:
    is_rocm = False
    logger.debug("Checking if ROCm platform is available.")
    try:
        import amdsmi

        amdsmi.amdsmi_init()
        try:
            if len(amdsmi.amdsmi_get_processor_handles()) > 0:
                is_rocm = True
                logger.debug("Confirmed ROCm platform is available.")
            else:
                logger.debug("ROCm platform is not available because no GPU is found.")
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception as e:
        # WSL2 librocdxg fallback
        import os
        import torch
        if "HSA_ENABLE_DXG_DETECTION" in os.environ and torch.cuda.is_available():
            logger.debug("ROCm platform detected via librocdxg (WSL2)")
            is_rocm = True
        else:
            logger.debug("ROCm platform is not available because: %s", str(e))

    return "vllm.platforms.rocm.RocmPlatform" if is_rocm else None
```

### 补丁 2: platforms/rocm.py

修改 `on_gfx1x()`, `on_mi3xx()`, `on_gfx9()`, `on_gfx950()` 函数:

```python
@cache
def on_gfx1x() -> bool:
    import os
    if "ROCM_ARCHITECTURE" in os.environ:
        GPU_ARCH = os.environ["ROCM_ARCHITECTURE"]
    else:
        GPU_ARCH = torch.cuda.get_device_properties("cuda").gcnArchName
    return any(arch in GPU_ARCH for arch in ["gfx11", "gfx12"])

# 对 on_mi3xx, on_gfx9, on_gfx950 做相同修改
```

## 验证安装

### 检查 ROCm

```bash
rocminfo | grep -E "Runtime|Agent"
```

### 检查 GPU

```bash
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

### 测试 vLLM

```bash
python -c "
from vllm import LLM, SamplingParams

llm = LLM(
    model='facebook/opt-125m',
    tensor_parallel_size=1,
    max_model_len=64,
    gpu_memory_utilization=0.15,
    enforce_eager=True
)

outputs = llm.generate('Hello', SamplingParams(max_tokens=20))
print('Response:', outputs[0].outputs[0].text)
print('vLLM is working!')
"
```

## 运行 vLLM 服务

### 下载模型 (使用镜像)

```bash
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import snapshot_download
snapshot_download('你的模型路径')
"
```

### 启动服务

```bash
vllm serve /models/gpt-oss-120b \
  --served-model-name gpt-oss-120b \
  --dtype auto \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.8 \
  --port 8000 \
  --async-scheduling
```

### 优化参数说明

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `max-model-len` | 32768 | 最大序列长度，根据显存调整 |
| `gpu-memory-utilization` | 0.8 | GPU 显存使用率，64GB 显存建议 0.8 |
| `tensor-parallel-size` | 1 | AI MAX 395 单卡使用 1 |
| `--dtype` | auto | 自动选择最佳精度 |

## 性能优化建议

### 1. 启用 Triton Flash Attention

```bash
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
```

### 2. 禁用 eager mode 提升性能

```bash
# 注意: eager mode 仅用于调试，生产环境建议关闭
# 但 AI MAX 395 在 WSL2 下可能需要保持 eager=True
```

### 3. 内存配置

- WSL2 建议分配 64GB 系统内存
- `gpu_memory_utilization` 建议 0.8 (64GB * 0.8 ≈ 51GB 用于 KV cache)

## 常见问题

### Q: amdsmi 初始化失败 (Error code: 34)

这是正常的 WSL2 警告，不影响功能。vLLM 通过 `HSA_ENABLE_DXG_DETECTION=1` 使用 librocdxg 访问 GPU。

### Q: HIP out of memory

增加 WSL 内存分配，或降低 `gpu_memory_utilization`。

### Q: EngineCore died unexpectedly

这通常是资源清理问题，不影响实际推理功能。模型仍能正常生成响应。

## 目录结构

```
/home/i/
├── flash-attention/     # flash-attention 源码
├── vllm/               # vllm v0.12.0 源码
├── librocdxg/          # WSL2 GPU 直通库
└── .venv/              # Python 虚拟环境
```

## 版本信息

| 组件 | 版本 |
|------|------|
| ROCm | 7.2.0 |
| vLLM | 0.12.0+rocm720 |
| flash-attention | 2.7.3-cktile |
| amdsmi | 7.0.2 |
| PyTorch | 2.10.0+rocm |

## 参考链接

- [vLLM 官方文档](https://docs.vllm.ai/)
- [ROCm 文档](https://rocm.docs.amd.com/)
- [AMD Ryzen AI MAX](https://www.amd.com/en/product/34482)
