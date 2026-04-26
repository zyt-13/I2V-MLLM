# 服务器环境说明

这个文件记录当前项目默认依赖的服务器环境，方便后续继续复现实验。

## 基础信息

- 用户名：`zyt`
- 项目根目录：`/data1/users/zyt/PycharmProjects/I2V`
- Conda 环境：`fgv2v`

常用启动方式：

```bash
conda activate fgv2v
cd /data1/users/zyt/PycharmProjects/I2V
```

## GPU

- GPU 型号：`L40`
- 默认按单卡运行
- 常用卡号：`0`、`1`

建议每次实验前先确认：

本次实验使用哪张卡，`0` 还是 `1`。

## Hugging Face 离线缓存

默认缓存根目录：

```bash
~/.cache/huggingface/hub
```

已知本地缓存模型：

- `models--Salesforce--blip2-opt-2.7b`
- `models--LanguageBind--Video-LLaVA-7B-hf`
- `models--openai--clip-vit-base-patch32`

默认离线环境变量：

```bash
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
HF_DATASETS_OFFLINE=1
```

## 数据集

当前主数据集：`MSVD-QA`

- 视频根目录：`/data1/datasets/MSVD-QA/video/YouTubeClips`
- 标注目录：`/data1/datasets/MSVD-QA/annotations`
- 训练标注：`/data1/datasets/MSVD-QA/annotations/train_qa.json`
- 验证标注：`/data1/datasets/MSVD-QA/annotations/val_qa.json`
- 测试标注：`/data1/datasets/MSVD-QA/annotations/test_qa.json`
- 映射文件：`/data1/datasets/MSVD-QA/annotations/youtube_mapping.txt`

默认运行划分：`test`
