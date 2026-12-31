"""Keep physical tape contact separate from downstream serve/let decisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn


class NetCordExtension(nn.Module):
    """Optional future classifier, trained only on verified non-fault frames.

    Accept frozen per-frame hidden features [B,C,T] and fault logits [B,T].
    The output is ordered as no contact, blocked, touched and crossed.
    No rule about the server or the service box belongs here.
    """

    def __init__(self, channels=32):
        super().__init__()
        self.cord = nn.Conv1d(channels, 1, 1)

    def forward(self, features, fault_logits):
        p = fault_logits.detach().sigmoid()
        conditional = self.cord(features.detach()).squeeze(1).sigmoid()
        return torch.stack(
            ((1 - p) * (1 - conditional), p, (1 - p) * conditional), dim=-1
        )


def physical_label(r, review):
    """Do not turn a non-fault label into evidence of no contact."""
    code = r["review"]
    frame = review.get("net_frame") if code in ("net", "let") else None
    status = {"net": "blocked", "let": "cord_over"}.get(code)
    if status is None and r["net_fault"] == 0:
        status = "non_fault_unspecified"
    return {
        "id": r["id"],
        "video_id": r["video_id"],
        "rally_id": r["rally_id"],
        "split": r["split"],
        "result": status,
        "net_fault": r["net_fault"],
        "first_contact": frame,
        "contact_frame_usable": frame is not None,
        "after_bounce": r["after_bounce"],
        "bounce_frame": r.get("bounce_frame"),
        "needs_cord_frame": code == "let" and frame is None,
    }


def prepare(root):
    raw = json.loads((root / "review/export.json").read_text())
    source = {(r["video_id"], r["rally_id"]): r for r in raw}
    output = []
    for tag in ("train", "val", "extra"):
        for row in json.loads((root / f"{tag}_labels.json").read_text()):
            output.append(physical_label(row, source[row["video_id"], row["rally_id"]]))
    (root / "net_contact_labels.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=1)
    )
    print(
        Counter(a["result"] for a in output),
        "missing cord times",
        sum(a["needs_cord_frame"] for a in output),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    prepare(p.parse_args().data)
