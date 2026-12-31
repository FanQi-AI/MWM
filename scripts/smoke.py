"""CPU smoke check using synthetic inputs and reduced network widths."""

from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from music_world_model.world.restored_e4 import (
    RestoredConfig,
    RestoredE4World,
    save_restored,
    load_restored,
)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = RestoredConfig(
        latent_dim=24,
        slow_dim=8,
        planner_width=16,
        planner_depth=1,
        planner_heads=4,
        executor_width=16,
        executor_depth=1,
        executor_heads=4,
        global_branch_dim=8,
        adapter_hidden_dim=16,
    )
    model = RestoredE4World(config)
    state = model.observe(
        dict(latents=torch.randn(2, 6, 4, 24), controls=torch.randn(2, 6, 4, 8))
    )
    following, prediction = model.step(state, use_bhc=True)
    _, future = model.step(following, use_bhc=True)
    loss = future.pred_latents.square().mean()
    loss.backward()
    if not torch.isfinite(loss) or model.planner.slow_head.weight.grad is None:
        raise RuntimeError("Joint forward/backward failed")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.pt"
        save_restored(path, model, codec_checkpoint="synthetic_smoke_only")
        restored, _ = load_restored(path)
        _, actual = restored.step(state, use_bhc=True)
        torch.testing.assert_close(
            actual.pred_latents, prediction.pred_latents, rtol=0, atol=0
        )
    print(
        "PASS: own-state rollout, BHC memory, joint gradients, checkpoint round trip (synthetic CPU check)"
    )


if __name__ == "__main__":
    main()
