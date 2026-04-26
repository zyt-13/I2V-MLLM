# OpenAI Judge 评测说明

这套评测接口用于在目标模型已经生成 `clean/adv` 问答答案之后，
再调用 `GPT-4o-mini` 一类 OpenAI 模型作为“裁判”，判断答案是否语义正确。

## 适用场景

- 目标模型输出是生成式自然语言，字符串完全匹配过严
- 希望更贴近论文中“Evaluation Model / Judge Model”的评测方式
- 需要在 `Video-LLaMA`、`Chat-UniVi`、`LLaVA-NeXT-Video`、`VideoChat` 等不同目标模型上复用同一套裁判逻辑

## 配置

默认配置位于：

```yaml
judge_model:
  type: "openai"
  model_name: "gpt-4o-mini"
  api_key_env: "OPENAI_API_KEY"
  base_url: ""
  temperature: 0.0
  max_output_tokens: 128
```

## 安装依赖

```bash
pip install -e .[openai]
```

或者：

```bash
pip install openai
```

## 运行前准备

先设置 API Key：

```bash
export OPENAI_API_KEY=your_api_key
```

## 运行命令

假设你已经有目标模型生成好的问答结果，例如：

```text
outputs/msvd_qa_test_full/videollama_eval_full.json
```

则可以继续运行：

```bash
python scripts/evaluate_openai_judge.py \
  --config configs/attack/fgv2v_server.yaml \
  --prediction-json outputs/msvd_qa_test_full/videollama_eval_full.json \
  --output-json outputs/msvd_qa_test_full/openai_judge_eval.json
```

## 输出内容

输出 JSON 包含：

- `summary`
- `judge_model`
- `num_skipped`
- `predictions`
- `skipped`

其中 `summary` 会统计：

- `clean_accuracy`
- `adv_accuracy`
- `attack_success_rate`
- `answer_change_rate`

每条 `predictions` 会额外记录：

- `clean_judgment.is_correct`
- `clean_judgment.short_reason`
- `adv_judgment.is_correct`
- `adv_judgment.short_reason`
