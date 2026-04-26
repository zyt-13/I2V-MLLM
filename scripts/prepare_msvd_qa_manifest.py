from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2v_attack.config import load_app_config


VIDEO_EXTENSIONS = (".avi", ".mp4", ".mkv", ".webm")
VID_PATTERN = re.compile(r"^vid(\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将 MSVD-QA 标注转换为项目使用的 jsonl manifest")
    parser.add_argument("--config", type=str, required=True, help="攻击配置文件路径")
    parser.add_argument("--split", type=str, default=None, help="数据划分，默认读取配置文件中的 split")
    parser.add_argument("--output", type=str, required=True, help="输出 manifest 路径")
    parser.add_argument(
        "--keep-missing",
        action="store_true",
        help="保留无法定位视频文件的样本；默认会跳过这些样本",
    )
    return parser.parse_args()


def _normalize_video_name(name: str) -> str:
    return Path(str(name).strip()).name


def _add_mapping_alias(mapping: dict[str, str], alias: str, target: str) -> None:
    alias = str(alias).strip()
    target = str(target).strip()
    if not alias or not target:
        return
    mapping[alias] = target


def _extract_vid_number(token: str) -> str | None:
    matched = VID_PATTERN.match(token.strip())
    if matched is None:
        return None
    return matched.group(1)


def load_mapping(mapping_file: Path) -> dict[str, str]:
    """
    参考文件格式:
    -4wsuPCjDBc_5_15 vid1
    -7KMZQEsJW4_205_208 vid2

    也就是: 真实视频名 -> vidN
    而标注里常见的是 vidN、N、真实视频名三种形式，因此这里统一建立别名。
    """
    mapping: dict[str, str] = {}
    with mapping_file.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            real_video_name = _normalize_video_name(parts[0])
            vid_name = parts[1].strip()
            vid_number = _extract_vid_number(vid_name)

            _add_mapping_alias(mapping, real_video_name, real_video_name)
            _add_mapping_alias(mapping, Path(real_video_name).stem, real_video_name)
            _add_mapping_alias(mapping, vid_name, real_video_name)

            if vid_number is not None:
                _add_mapping_alias(mapping, vid_number, real_video_name)

    return mapping


def _candidate_video_paths(video_root: Path, raw_name: str) -> list[Path]:
    raw_name = str(raw_name).strip()
    if not raw_name:
        return []

    candidate = Path(raw_name)
    if candidate.suffix:
        return [video_root / candidate.name]

    return [video_root / f"{candidate.name}{ext}" for ext in VIDEO_EXTENSIONS] + [video_root / candidate.name]


def _resolve_existing_video_path(video_root: Path, raw_name: str) -> Path | None:
    for path in _candidate_video_paths(video_root, raw_name):
        if path.exists():
            return path

    stem = Path(str(raw_name)).stem
    if stem:
        matches = sorted(video_root.glob(f"{stem}.*"))
        if matches:
            return matches[0]
    return None


def _candidate_aliases(candidate: str) -> list[str]:
    candidate = candidate.strip()
    aliases = [candidate]

    stem = Path(candidate).stem
    if stem and stem not in aliases:
        aliases.append(stem)

    vid_number = _extract_vid_number(candidate)
    if vid_number is not None and vid_number not in aliases:
        aliases.append(vid_number)

    if candidate.isdigit():
        vid_alias = f"vid{candidate}"
        if vid_alias not in aliases:
            aliases.append(vid_alias)

    return aliases


def resolve_video_path(item: dict, video_root: Path, mapping: dict[str, str]) -> str:
    candidates = [
        item.get("video_name"),
        item.get("video"),
        item.get("video_id"),
        item.get("vid"),
        item.get("youtube_id"),
        item.get("video_key"),
    ]
    candidates = [candidate for candidate in candidates if candidate is not None and candidate != ""]

    for candidate in candidates:
        candidate_str = str(candidate).strip()

        existing = _resolve_existing_video_path(video_root, candidate_str)
        if existing is not None:
            return str(existing)

        for alias in _candidate_aliases(candidate_str):
            mapped = mapping.get(alias)
            if mapped is None:
                continue

            existing = _resolve_existing_video_path(video_root, mapped)
            if existing is not None:
                return str(existing)

    raise FileNotFoundError(f"无法为样本定位视频文件: {item}")


def normalize_record(index: int, item: dict, video_root: Path, mapping: dict[str, str]) -> dict:
    sample_id = item.get("id") or item.get("question_id") or item.get("qid") or f"msvd_qa_{index:06d}"
    question = item.get("question") or item.get("q") or ""
    answer = item.get("answer") or item.get("a") or ""
    return {
        "id": str(sample_id),
        "video_path": resolve_video_path(item, video_root, mapping),
        "question": question,
        "answer": answer,
    }


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)

    split = args.split or config.dataset.split
    split_to_annotation = {
        "train": config.dataset.train_annotation,
        "val": config.dataset.val_annotation,
        "test": config.dataset.test_annotation,
    }
    annotation_path = Path(split_to_annotation[split])
    video_root = Path(config.dataset.video_root)
    mapping = load_mapping(Path(config.dataset.mapping_file))

    with annotation_path.open("r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_written = 0
    num_skipped = 0
    skipped_records: list[dict] = []

    with output_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(raw_items):
            try:
                record = normalize_record(index=index, item=item, video_root=video_root, mapping=mapping)
            except Exception as exc:
                num_skipped += 1
                skipped_records.append(
                    {
                        "index": index,
                        "item": item,
                        "error": str(exc),
                    }
                )
                if args.keep_missing:
                    fallback_question = item.get("question") or item.get("q") or ""
                    fallback_answer = item.get("answer") or item.get("a") or ""
                    fallback_id = item.get("id") or item.get("question_id") or item.get("qid") or f"msvd_qa_{index:06d}"
                    handle.write(
                        json.dumps(
                            {
                                "id": str(fallback_id),
                                "video_path": "",
                                "question": fallback_question,
                                "answer": fallback_answer,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    num_written += 1
                continue

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            num_written += 1

    if skipped_records:
        skipped_path = output_path.with_name(f"{output_path.stem}_skipped.json")
        with skipped_path.open("w", encoding="utf-8") as handle:
            json.dump(skipped_records, handle, ensure_ascii=False, indent=2)
        print(f"跳过样本数: {num_skipped}，详情见: {skipped_path}")

    print(f"已生成 {split} manifest: {output_path}")
    print(f"写入样本数: {num_written}")


if __name__ == "__main__":
    main()
