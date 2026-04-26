# 评测模型目录

这个目录用于统一存放各类目标视频多模态大模型的代码、权重说明和环境配置。

建议约定：

- 每个模型一个独立子目录
- 子目录里可以继续放：
  - `repo/`：模型仓库代码
  - `weights/`：模型权重或权重软链接说明
  - `env/`：环境说明、依赖文件或启动脚本
  - `notes.md`：该模型的接入备注

当前已预留的模型目录：

- `Video-LLaMA/`
- `Chat-UniVi/`
- `LLaVA-NeXT-Video/`
- `VideoChat/`

如果后续继续扩展，可以按同样方式新增子目录。

## 服务器快速收拢

如果你已经在服务器上安装好了 `Video-LLaMA` 及相关权重，可以在项目根目录执行：

```bash
bash scripts/sync_videollama_assets.sh
```

默认会用软链接把常用资源统一整理到：

```text
eval_models/Video-LLaMA/
```

如果你明确需要真实复制文件，可执行：

```bash
bash scripts/sync_videollama_assets.sh --mode copy
```

注意：`copy` 会占用大量磁盘空间，通常更推荐 `link`。
