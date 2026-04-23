"""
Synthetic data generator.

Run: python -m data.generate --out data/generated/requests.jsonl --n 1000

For non-technical readers: we need fake booking examples to train and test
the system before real customers arrive. This file creates them using
realistic templates for Vietnamese home services.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# (template, brands, symptoms, service_type)
_TEMPLATES = [
    ("Máy giặt {brand} {symptom}.",
     ["Samsung", "LG", "Toshiba", "Panasonic", "Aqua", "Electrolux"],
     ["không vắt được", "không lên nguồn", "không xả nước", "báo lỗi E5", "rung lắc mạnh"],
     "appliance_repair"),
    ("Điều hòa {brand} {symptom}.",
     ["Daikin", "Mitsubishi", "Panasonic", "LG", "Toshiba"],
     ["không mát", "kêu to", "chảy nước", "báo lỗi P8", "ngừng hoạt động"],
     "appliance_repair"),
    ("Tủ lạnh {brand} {symptom}.",
     ["LG", "Hitachi", "Electrolux", "Samsung", "Panasonic"],
     ["không làm lạnh", "kêu ồn", "không làm đá", "rò gas", "ngăn đông không đông"],
     "appliance_repair"),
    ("Ống nước {location} {symptom}.",
     [""],
     ["bếp bị rò rỉ", "nhà vệ sinh bị tắc", "bồn rửa chảy chậm", "trong tường rò nước"],
     "plumbing"),
    ("Cần thợ {action} {detail}.",
     [""],
     ["lau chùi nhà 3 tầng Chủ nhật", "dọn nhà tổng thể trước Tết",
      "vệ sinh máy lạnh định kỳ", "dọn sau sửa chữa"],
     "cleaning"),
    ("Hệ thống điện nhà {symptom}.",
     [""],
     ["bị nhảy cầu giao liên tục", "cần kiểm tra toàn bộ", "mất điện 1 phòng",
      "ổ cắm cháy đen"],
     "electrical"),
]


def generate_one(rng: random.Random) -> dict:
    template, brands, symptoms, stype = rng.choice(_TEMPLATES)
    brand = rng.choice(brands)
    symptom = rng.choice(symptoms)
    # Some templates use {location}, {action}, {detail} — same slot type semantically
    text = (
        template
        .replace("{brand} ", f"{brand} " if brand else "")
        .replace("{symptom}", symptom)
        .replace("{location} ", "")
        .replace("{action} ", "")
        .replace("{detail}", "")
        .replace("  ", " ")
        .strip()
    )
    return {"text": text, "language": "vi", "true_service_type": stype}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _ in range(args.n):
            f.write(json.dumps(generate_one(rng), ensure_ascii=False) + "\n")
    print(f"Wrote {args.n} synthetic requests to {out_path}")


if __name__ == "__main__":
    main()
