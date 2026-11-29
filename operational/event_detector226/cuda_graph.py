"""Fixed batch-one CUDA graph for the event detector including proposal decoding."""

import torch
from torch.nn import functional

from operational.event_detector226.train import CenterDetector


def proposal_tensor(p: torch.Tensor) -> torch.Tensor:
    """Return the frozen detector's top-32 native-plane boxes on the original device."""
    p = p.float()
    score = p[:, :1].sigmoid()
    peaks = score == functional.max_pool2d(score, 3, 1, 1)
    score, idx = score.masked_fill(~peaks, -1).flatten(1).topk(32)
    offsets = p[:, 1:].flatten(2).gather(2, idx[:, None].expand(-1, 4, -1))
    cx, cy = ((idx % 80) + offsets[:, 0]) * 16, ((idx // 80) + offsets[:, 1]) * 16
    w, h = (offsets[:, 2:].clamp(-4, 5).exp() * 8).unbind(1)
    return torch.stack(
        [
            (cx - w).clamp(0, 1279),
            (cy - h).clamp(0, 719),
            (cx + w).clamp(0, 1279),
            (cy + h).clamp(0, 719),
            score,
        ],
        -1,
    )


class GraphDetector:
    """Replay the same kernels and copy only the events raster and decoded boxes."""

    def __init__(self, model: CenterDetector) -> None:
        self.input = torch.zeros((1, 2, 180, 320), device="cuda", dtype=torch.uint8)
        self.graph = torch.cuda.CUDAGraph()
        initial = torch.cuda.current_stream()
        warm = torch.cuda.Stream()
        warm.wait_stream(initial)

        def forward() -> torch.Tensor:
            image = (self.input.float() / 255).contiguous(memory_format=torch.channels_last)
            return proposal_tensor(model(image))

        with torch.cuda.stream(warm):
            for _ in range(3):
                forward()
        initial.wait_stream(warm)
        with torch.cuda.graph(self.graph):
            self.output = forward()

    def __call__(self, image: torch.Tensor) -> list[list[float]]:
        self.input.copy_(image)
        self.graph.replay()
        return self.output[0].cpu().tolist()
