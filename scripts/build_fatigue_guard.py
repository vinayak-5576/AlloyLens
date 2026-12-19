"""Generate train-only Fatigue Route & Condition Guard artifact."""

from __future__ import annotations

import json

from alloylens.durability.fatigue_guard import build_fatigue_route_guard


def main() -> None:
    guard = build_fatigue_route_guard(save=True)
    summary = {
        "guard_id": guard["guard_id"],
        "guard_version": guard["guard_version"],
        "train_rows": guard["train_rows"],
        "train_groups": guard["train_groups"],
        "recipes": [
            {
                "recipe_id": r["recipe_id"],
                "label": r["label"],
                "train_row_count": r["train_row_count"],
                "train_group_count": r["train_group_count"],
                "observed_unique_ht_templates": r["observed_unique_ht_templates"],
                "limited_evidence": r["limited_evidence"],
            }
            for r in guard["observed_recipes"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
