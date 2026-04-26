# 论文方法拆解

这个文件用于把论文方法和代码实现一一对齐，方便后续继续补实验。

## 1. 输入与代理模型

- 输入是视频问答样本：`video + question + answer`
- 先将 `question + answer` 转成描述性 caption
- 再把视频切成多个 clip，每个 clip 取一个关键帧送入图像多模态代理模型

## 2. Vision Attack

这一阶段只看视觉编码器输出，目标是同时破坏：

- 单帧内容表征
- 多帧之间的时间关系

代码对应：

- `src/i2v_attack/attacks/losses.py::intra_frame_loss`
- `src/i2v_attack/attacks/losses.py::inter_frame_loss`

## 3. Projector Attack

这一阶段继续攻击视觉到语言的对齐层，目标是：

- 拉开干净视觉特征与对抗视觉特征
- 让对抗视觉特征偏离文本语义

代码对应：

- `src/i2v_attack/attacks/losses.py::projector_feature_loss`
- `src/i2v_attack/attacks/losses.py::cross_modal_loss`

## 4. 扰动传播

关键思想是“只优化关键帧，再传播到整段视频”，这样更容易迁移到未知采样策略。

代码对应：

- `src/i2v_attack/data/sampling.py::split_video_to_keyframes`
- `src/i2v_attack/data/sampling.py::propagate_perturbation_to_video`

## 5. 当前工程化取舍

为了先让项目可复用、可扩展，当前仓库做了这几个取舍：

- 默认代理模型先提供 BLIP-2 适配器
- caption 默认先走规则模板，便于离线复现
- 如果你有外部 API，可以切到 `openai` captioner，更接近论文做法
