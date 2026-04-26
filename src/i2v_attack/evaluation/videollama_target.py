from __future__ import annotations

import json
import subprocess
from pathlib import Path

from i2v_attack.config import TargetModelConfig
from i2v_attack.evaluation.base import BaseVideoQAModel

PROTOCOL_PREFIX = "__I2VJSON__"


class VideoLLaMATargetModel(BaseVideoQAModel):
    def __init__(self, config: TargetModelConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._request_id = 0

    def _validate(self) -> None:
        if not self.config.weights_path:
            raise ValueError("target_model.weights_path 不能为空，无法加载 Video-LLaMA 权重。")
        if not self.config.repo_root:
            raise ValueError("target_model.repo_root 不能为空，无法定位 Video-LLaMA 仓库。")
        if not self.config.inference_script:
            raise ValueError("target_model.inference_script 不能为空，无法调用 Video-LLaMA 包装脚本。")
        if not self.config.cfg_path:
            raise ValueError("target_model.cfg_path 不能为空，无法定位 Video-LLaMA 的 eval yaml。")
        if not self.config.llama_model_path:
            raise ValueError("target_model.llama_model_path 不能为空，请填写 Vicuna/LLaMA 基座模型目录。")

    def _build_command(self) -> list[str]:
        inference_script = Path(self.config.inference_script)
        if not inference_script.exists():
            raise FileNotFoundError(f"找不到 Video-LLaMA 包装脚本: {inference_script}")

        repo_root = Path(self.config.repo_root)
        if not repo_root.exists():
            raise FileNotFoundError(f"找不到 Video-LLaMA 仓库目录: {repo_root}")

        cfg_path = Path(self.config.cfg_path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"找不到 Video-LLaMA 配置文件: {cfg_path}")

        weights_path = Path(self.config.weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"找不到 Video-LLaMA 权重文件: {weights_path}")

        llama_model_path = Path(self.config.llama_model_path)
        if not llama_model_path.exists():
            raise FileNotFoundError(f"找不到 Vicuna/LLaMA 基座模型目录: {llama_model_path}")

        return [
            self.config.python_bin,
            str(inference_script),
            "--server",
            "--repo-root",
            str(repo_root),
            "--cfg-path",
            str(cfg_path),
            "--weights-path",
            str(weights_path),
            "--llama-model-path",
            str(llama_model_path),
            "--gpu-id",
            str(self.config.gpu_id),
            "--model-type",
            self.config.model_type,
            "--num-beams",
            str(self.config.num_beams),
            "--temperature",
            str(self.config.temperature),
            "--max-new-tokens",
            str(self.config.max_new_tokens),
        ]

    def _resolve_video_path(self, video_path: str) -> str:
        candidate = Path(video_path)
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
        else:
            candidate = candidate.resolve()

        if not candidate.exists():
            raise FileNotFoundError(f"找不到视频文件: {candidate}")
        return str(candidate)

    def _read_protocol_message(self) -> dict:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("Video-LLaMA 常驻进程尚未启动。")

        while True:
            line = self._process.stdout.readline()
            if line == "":
                raise RuntimeError(
                    "Video-LLaMA 常驻进程意外退出。\n"
                    f"returncode: {self._process.poll()}"
                )

            line = line.strip()
            if not line or not line.startswith(PROTOCOL_PREFIX):
                continue

            return json.loads(line[len(PROTOCOL_PREFIX) :])

    def _ensure_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return

        self._validate()
        command = self._build_command()
        repo_root = Path(self.config.repo_root)
        self._process = subprocess.Popen(
            command,
            cwd=repo_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

        ready_message = self._read_protocol_message()
        if ready_message.get("event") != "ready":
            raise RuntimeError(f"Video-LLaMA 常驻进程初始化失败: {ready_message}")

    def answer(self, video_path: str, question: str) -> str:
        self._ensure_process()
        assert self._process is not None
        assert self._process.stdin is not None

        resolved_video_path = self._resolve_video_path(video_path)
        self._request_id += 1
        request = {
            "id": self._request_id,
            "video_path": resolved_video_path,
            "question": question,
        }
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self._process.stdin.flush()

        while True:
            message = self._read_protocol_message()
            if message.get("id") != self._request_id:
                continue
            if message.get("event") == "result":
                return str(message["answer"]).strip()
            if message.get("event") == "error":
                raise RuntimeError(str(message.get("error", "Video-LLaMA 推理失败。")))
            raise RuntimeError(f"未知的 Video-LLaMA 协议消息: {message}")

    def close(self) -> None:
        if self._process is None:
            return
        if self._process.stdin is not None:
            self._process.stdin.close()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=10)
        self._process = None
