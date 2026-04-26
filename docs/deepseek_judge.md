# DeepSeek Judge 评测说明

项目现在支持把 DeepSeek 兼容 API 作为语义裁判，用于评估目标模型生成的 `clean/adv` 答案是否正确。

## 配置示例

在 `configs/attack/fgv2v_server.yaml` 中可写成：

```yaml
judge_model:
  type: "deepseek"
  model_name: "deepseek-v4-pro"
  api_key_env: "DEEPSEEK_API_KEY"
  base_url: "https://api.deepseek.com"
  temperature: 0.0
  max_output_tokens: 128
```

如果你想切换成更快版本，也可以把 `model_name` 改成 `deepseek-v4-flash`。

## 依赖

```bash
pip install -e .[openai]
```

或：

```bash
pip install openai
```

## 运行前准备

先设置环境变量：

```bash
export DEEPSEEK_API_KEY=your_api_key
```

## 运行命令

```bash
python scripts/evaluate_openai_judge.py \
  --config configs/attack/fgv2v_server.yaml \
  --prediction-json outputs/msvd_qa_test_full/videollama_eval_full.json \
  --output-json outputs/msvd_qa_test_full/deepseek_judge_eval.json
```

说明：

- 脚本名仍然叫 `evaluate_openai_judge.py`，但现在内部会根据 `judge_model.type` 自动选择 `openai` 或 `deepseek`
- 输入文件应是目标模型已经生成好的问答结果
- 输出统计包含 `clean_accuracy`、`adv_accuracy`、`attack_success_rate` 和 `answer_change_rate`
