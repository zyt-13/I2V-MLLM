from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SampleRecord:
    sample_id: str
    video_path: str
    question: str
    answer: str
    caption_text: str | None = None


def load_manifest(path: str | Path) -> list[SampleRecord]:
    samples: list[SampleRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            samples.append(
                SampleRecord(
                    sample_id=item["id"],
                    video_path=item["video_path"],
                    question=item["question"],
                    answer=item["answer"],
                    caption_text=item.get("caption_text"),
                )
            )
    return samples

