# I2V-MLLM Attack Reproduction

这是一个按照论文《Transferability of Adversarial Attacks in Video-based MLLMs: A Cross-modal Image-to-Video Approach》搭建的复现项目。当前版本已经根据你的服务器环境做了定制，默认面向 `I2V` 项目目录、L40 单卡运行、Hugging Face 离线缓存以及 `MSVD-QA` 测试集。

## 项目结构

```text
I2V/
├─ configs/
│  ├─ attack/default.yaml
│  ├─ attack/fgv2v_server.yaml
│  └─ data/msvd_qa_test.yaml
├─ docs/
│  ├─ paper_method.md
│  └─ server_setup.md
├─ examples/
│  └─ manifests/demo_manifest.jsonl
├─ scripts/
│  ├─ run_attack.py
│  ├─ evaluate_results.py
│  └─ prepare_msvd_qa_manifest.py
└─ src/i2v_attack/
```

## 已按你的环境更新的内容

1. 新增服务器配置字段：用户名、项目根目录、Conda 环境、GPU 信息。
2. 新增运行时配置字段：`local_files_only`、离线环境变量、HF 缓存目录。
3. 默认代理模型支持从本地 Hugging Face 缓存离线加载。
4. 新增 `MSVD-QA` 数据集路径配置和测试集默认设置。
5. 新增 `prepare_msvd_qa_manifest.py`，可把 `MSVD-QA` 标注转成项目需要的 `jsonl manifest`。
6. `run_attack.py` 新增 `--gpu-id` 参数，方便单卡切换 `0/1`。

## 服务器默认信息

- 用户名：`zyt`
- 项目根目录：`/data1/users/zyt/PycharmProjects/I2V`
- Conda 环境：`fgv2v`
- GPU：`L40`
- 常用卡号：`0`、`1`
- HF 缓存目录：`~/.cache/huggingface/hub`
- 默认离线变量：
  - `HF_HUB_OFFLINE=1`
  - `TRANSFORMERS_OFFLINE=1`
  - `HF_DATASETS_OFFLINE=1`

## 推荐使用流程

### 1. 进入环境

```bash
conda activate fgv2v
cd /data1/users/zyt/PycharmProjects/I2V
```

### 2. 先生成 MSVD-QA test manifest

```bash
python scripts/prepare_msvd_qa_manifest.py \
  --config configs/attack/fgv2v_server.yaml \
  --split test \
  --output examples/manifests/msvd_qa_test.jsonl
```

### 3. 再运行攻击

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_attack.py \
  --config configs/attack/fgv2v_server.yaml \
  --manifest examples/manifests/msvd_qa_test.jsonl \
  --output-dir outputs/msvd_qa_test \
  --gpu-id 0
```

也可以改成 `--gpu-id 1`。

## 默认建议

后续开始实验前，默认先确认一句：

本次实验使用哪张卡，`0` 还是 `1`。

## 当前实现说明

项目仍然保持论文主流程：

1. `Vision Attack`：破坏关键帧的空间与时间表征。
2. `Projector Attack`：破坏视觉到语言的投影对齐。
3. `Perturbation Propagation`：把关键帧扰动传播到完整视频。

对应代码位置：

- 攻击核心：[i2v_mllm.py](F:/CodexProjects/I2V/src/i2v_attack/attacks/i2v_mllm.py)
- 关键帧与传播：[sampling.py](F:/CodexProjects/I2V/src/i2v_attack/data/sampling.py)
- 代理模型：[blip2_surrogate.py](F:/CodexProjects/I2V/src/i2v_attack/models/blip2_surrogate.py)
- 入口脚本：[run_attack.py](F:/CodexProjects/I2V/scripts/run_attack.py)

## Video-LLaMA 评估

当前项目已经把目标评测模型切换为 `Video-LLaMA` 配置模式，默认权重路径为：

```bash
/data1/models/video-llama/finetune-vicuna7b-v2.pth
```

评测入口：

```bash
python scripts/evaluate_videollama.py \
  --config configs/attack/fgv2v_server.yaml \
  --result-json outputs/msvd_qa_test/results.json \
  --output-json outputs/msvd_qa_test/videollama_eval.json
```

说明：

- 当前评测模块已经支持 clean/adv 准确率、ASR、答案变化率统计。
- 当前项目已经自带 `scripts/videollama_infer.py` 作为非交互式包装脚本。
- 你需要在 `configs/attack/fgv2v_server.yaml` 里至少确认两项：
  - `target_model.repo_root`
  - `target_model.llama_model_path`
- 另外建议确认：
  - `target_model.cfg_path`
  - `target_model.weights_path`
