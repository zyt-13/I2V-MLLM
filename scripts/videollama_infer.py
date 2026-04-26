from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml

PROTOCOL_PREFIX = "__I2VJSON__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video-LLaMA 单样本/常驻推理包装脚本")
    parser.add_argument("--repo-root", type=str, required=True, help="Video-LLaMA 仓库根目录")
    parser.add_argument("--cfg-path", type=str, required=True, help="Video-LLaMA 原始配置文件路径")
    parser.add_argument("--weights-path", type=str, required=True, help="Video-LLaMA 微调权重路径")
    parser.add_argument("--llama-model-path", type=str, required=True, help="Vicuna/LLaMA 基座模型目录")
    parser.add_argument("--gpu-id", type=int, default=0, help="使用的 GPU 编号")
    parser.add_argument("--model-type", type=str, default="vicuna", help="LLM 类型，通常填 vicuna")
    parser.add_argument("--num-beams", type=int, default=1, help="beam search 数量")
    parser.add_argument("--temperature", type=float, default=1.0, help="解码温度")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="最大生成 token 数")
    parser.add_argument(
        "--bert-tokenizer-path",
        type=str,
        default=os.environ.get("BERT_BASE_UNCASED_PATH", "/data1/models/bert-base-uncased"),
        help="本地 bert-base-uncased 目录，用于离线环境兼容",
    )
    parser.add_argument(
        "--eva-vit-path",
        type=str,
        default=os.environ.get("EVA_VIT_G_PATH", ""),
        help="本地 EVA-ViT-G 权重路径；若提供则拦截联网下载",
    )
    parser.add_argument(
        "--qformer-path",
        type=str,
        default=os.environ.get("QFORMER_PRETRAINED_PATH", ""),
        help="本地 Q-Former/BLIP-2 权重路径；若提供则拦截联网下载",
    )

    parser.add_argument("--video-path", type=str, help="输入视频路径")
    parser.add_argument("--question", type=str, help="待提问的问题")
    parser.add_argument("--output-json", type=str, help="预测结果输出路径")
    parser.add_argument("--server", action="store_true", help="以常驻服务模式运行，接收 stdin JSONL 请求")
    return parser.parse_args()


def emit_protocol_message(payload: dict[str, Any]) -> None:
    sys.stdout.write(f"{PROTOCOL_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
    sys.stdout.flush()


def setup_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def install_torchvision_compat_shims() -> None:
    try:
        import torchvision.transforms.functional_tensor  # type: ignore # noqa: F401
    except ModuleNotFoundError:
        try:
            import torchvision.transforms._functional_tensor as functional_tensor  # type: ignore

            shim = types.ModuleType("torchvision.transforms.functional_tensor")
            shim.__dict__.update(functional_tensor.__dict__)
            sys.modules["torchvision.transforms.functional_tensor"] = shim
        except ModuleNotFoundError:
            pass


def force_offline_huggingface_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    cache_root = str(Path("~/.cache/huggingface/hub").expanduser())
    os.environ.setdefault("HF_HUB_CACHE", cache_root)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", cache_root)


def install_local_bert_redirects(tokenizer_path: str) -> None:
    resolved = Path(tokenizer_path).expanduser().resolve()
    os.environ["BERT_BASE_UNCASED_PATH"] = str(resolved)

    from transformers import BertConfig, BertTokenizer

    original_tokenizer_from_pretrained = BertTokenizer.from_pretrained
    original_config_from_pretrained = BertConfig.from_pretrained

    def _redirect_target(pretrained_model_name_or_path: str, kwargs: dict[str, Any]) -> str:
        target = pretrained_model_name_or_path
        if pretrained_model_name_or_path == "bert-base-uncased":
            target = str(resolved)
            kwargs.setdefault("local_files_only", True)
        return target

    def _redirected_tokenizer_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        target = _redirect_target(pretrained_model_name_or_path, kwargs)
        return original_tokenizer_from_pretrained.__func__(cls, target, *args, **kwargs)

    def _redirected_config_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        target = _redirect_target(pretrained_model_name_or_path, kwargs)
        return original_config_from_pretrained.__func__(cls, target, *args, **kwargs)

    BertTokenizer.from_pretrained = classmethod(_redirected_tokenizer_from_pretrained)
    BertConfig.from_pretrained = classmethod(_redirected_config_from_pretrained)


def install_local_pretrained_redirects(eva_vit_path: str, qformer_path: str) -> None:
    resolved_eva = None
    resolved_qformer = None

    if eva_vit_path:
        resolved_eva = Path(eva_vit_path).expanduser().resolve()
        if not resolved_eva.exists():
            raise FileNotFoundError(f"未找到本地 EVA-ViT-G 权重: {resolved_eva}")
        os.environ["EVA_VIT_G_PATH"] = str(resolved_eva)

    if qformer_path:
        resolved_qformer = Path(qformer_path).expanduser().resolve()
        if not resolved_qformer.exists():
            raise FileNotFoundError(f"未找到本地 Q-Former/BLIP-2 权重: {resolved_qformer}")
        os.environ["QFORMER_PRETRAINED_PATH"] = str(resolved_qformer)

    if not resolved_eva and not resolved_qformer:
        return

    def _is_eva_request(url: str) -> bool:
        lower = url.lower()
        return ("eva" in lower and "vit" in lower) or "eva_vit_g" in lower or "eva02" in lower

    def _is_qformer_request(url: str) -> bool:
        lower = url.lower()
        return (
            "q_former" in lower
            or "qformer" in lower
            or "blip2_pretrained" in lower
            or "blip2" in lower
            or "blip" in lower
            or "pretrain_flant5" in lower
            or "pretrained_flant5" in lower
            or "flant5" in lower
            or "flan" in lower
            or "t5" in lower
            or "salesforce" in lower
            or ("googleapis" in lower and lower.endswith(".pth"))
        )

    def _redirect(url: str) -> str:
        if resolved_eva and _is_eva_request(url):
            return str(resolved_eva)
        if resolved_qformer and _is_qformer_request(url):
            return str(resolved_qformer)
        return ""

    import timm.models._hub as timm_hub_private

    original_private_download = timm_hub_private.download_cached_file

    def _patched_private_download(url: str, check_hash: bool = True, progress: bool = False):
        redirected = _redirect(url)
        if redirected:
            return redirected
        return original_private_download(url, check_hash=check_hash, progress=progress)

    timm_hub_private.download_cached_file = _patched_private_download

    try:
        import timm.models.hub as timm_hub_public  # type: ignore

        original_public_download = timm_hub_public.download_cached_file

        def _patched_public_download(url: str, check_hash: bool = True, progress: bool = False):
            redirected = _redirect(url)
            if redirected:
                return redirected
            return original_public_download(url, check_hash=check_hash, progress=progress)

        timm_hub_public.download_cached_file = _patched_public_download
    except ModuleNotFoundError:
        pass

    try:
        import video_llama.common.dist_utils as dist_utils

        original_dist_download = dist_utils.download_cached_file

        def _patched_dist_download(url: str, check_hash: bool = True, progress: bool = False):
            redirected = _redirect(url)
            if redirected:
                return redirected
            return original_dist_download(url, check_hash=check_hash, progress=progress)

        dist_utils.download_cached_file = _patched_dist_download
        if hasattr(dist_utils, "timm_hub"):
            dist_utils.timm_hub.download_cached_file = _patched_private_download
    except ModuleNotFoundError:
        pass

    for module_name in ("video_llama.models.eva_vit", "video_llama.models.blip2"):
        try:
            module = __import__(module_name, fromlist=["download_cached_file"])
            if hasattr(module, "download_cached_file"):
                original_module_download = module.download_cached_file

                def _patched_module_download(url: str, check_hash: bool = True, progress: bool = False):
                    redirected = _redirect(url)
                    if redirected:
                        return redirected
                    return original_module_download(url, check_hash=check_hash, progress=progress)

                module.download_cached_file = _patched_module_download
        except ModuleNotFoundError:
            pass


def load_and_sanitize_videollama_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r'(^\s*llama_model:\s*).*$', r'\1"ckpt/vicuna-7b/"', text, flags=re.MULTILINE)
    text = re.sub(r'(^\s*ckpt:\s*).*$', r'\1"path/pretrained_visual_branch_ckpt"', text, flags=re.MULTILINE)
    return yaml.safe_load(text)


@dataclass
class VideoLLaMAInferenceSession:
    chat: Any
    default_conversation: Any
    conv_llava_llama_2: Any
    model_type: str
    num_beams: int
    temperature: float
    max_new_tokens: int

    @classmethod
    def create(cls, args: argparse.Namespace) -> "VideoLLaMAInferenceSession":
        repo_root = Path(args.repo_root).resolve()
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        force_offline_huggingface_env()
        install_torchvision_compat_shims()
        install_local_bert_redirects(args.bert_tokenizer_path)

        from video_llama.common.config import Config
        from video_llama.common.dist_utils import get_rank
        from video_llama.common.registry import registry
        from video_llama.conversation.conversation_video import Chat, conv_llava_llama_2, default_conversation

        import video_llama.datasets.builders  # noqa: F401
        import video_llama.models  # noqa: F401
        import video_llama.processors  # noqa: F401
        import video_llama.runners  # noqa: F401
        import video_llama.tasks  # noqa: F401

        install_local_pretrained_redirects(args.eva_vit_path, args.qformer_path)

        original_cfg_path = Path(args.cfg_path).resolve()
        cfg_data = load_and_sanitize_videollama_yaml(original_cfg_path)
        cfg_data["model"]["ckpt"] = str(Path(args.weights_path).resolve())
        cfg_data["model"]["llama_model"] = str(Path(args.llama_model_path).resolve())

        with tempfile.TemporaryDirectory(prefix="videollama_cfg_") as tmp_dir:
            cfg_path = Path(tmp_dir) / "eval.yaml"
            with cfg_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(cfg_data, handle, allow_unicode=True, sort_keys=False)

            namespace = argparse.Namespace(
                cfg_path=str(cfg_path),
                gpu_id=args.gpu_id,
                model_type=args.model_type,
                options=None,
            )
            cfg = Config(namespace)

            run_seed = getattr(cfg.run_cfg, "seed", 42)
            seed = run_seed + get_rank()
            setup_seeds(seed)

            model_config = cfg.model_cfg
            model_config.device_8bit = args.gpu_id
            model_cls = registry.get_model_class(model_config.arch)
            device = f"cuda:{args.gpu_id}"

            with contextlib.redirect_stdout(sys.stderr):
                model = model_cls.from_config(model_config).to(device)
                model.eval()
                vis_processor_cfg = cfg.datasets_cfg.webvid.vis_processor.train
                vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
                chat = Chat(model, vis_processor, device=device)

        return cls(
            chat=chat,
            default_conversation=default_conversation,
            conv_llava_llama_2=conv_llava_llama_2,
            model_type=args.model_type,
            num_beams=args.num_beams,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )

    def answer(self, video_path: str, question: str) -> str:
        chat_state = (
            self.default_conversation.copy()
            if self.model_type == "vicuna"
            else self.conv_llava_llama_2.copy()
        )
        chat_state.system = (
            "You are able to understand the visual content that the user provides. "
            "Answer the question with a short phrase or a single word whenever possible."
        )
        img_list: list[Any] = []
        concise_question = (
            f"{question}\n"
            "Respond with only the final short answer, without explanation."
        )

        with contextlib.redirect_stdout(sys.stderr):
            self.chat.upload_video_without_audio(video_path, chat_state, img_list)
            self.chat.ask(concise_question, chat_state)
            answer = self.chat.answer(
                conv=chat_state,
                img_list=img_list,
                num_beams=self.num_beams,
                temperature=self.temperature,
                max_new_tokens=self.max_new_tokens,
                max_length=2000,
            )[0]

        return str(answer).strip()


def run_single(args: argparse.Namespace) -> None:
    if not args.video_path or not args.question or not args.output_json:
        raise ValueError("单样本模式必须提供 --video-path --question --output-json")

    session = VideoLLaMAInferenceSession.create(args)
    answer = session.answer(args.video_path, args.question)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump({"answer": answer}, handle, ensure_ascii=False, indent=2)


def run_server(args: argparse.Namespace) -> None:
    session = VideoLLaMAInferenceSession.create(args)
    emit_protocol_message({"event": "ready"})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        try:
            payload = json.loads(line)
            request_id = payload.get("id")
            video_path = str(payload["video_path"])
            question = str(payload["question"])
            answer = session.answer(video_path, question)
            emit_protocol_message({"event": "result", "id": request_id, "answer": answer})
        except Exception as exc:
            emit_protocol_message({"event": "error", "id": payload.get("id") if "payload" in locals() else None, "error": str(exc)})


def main() -> None:
    args = parse_args()
    if args.server:
        run_server(args)
        return
    run_single(args)


if __name__ == "__main__":
    main()
