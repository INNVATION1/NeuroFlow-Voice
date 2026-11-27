"""Phase 3 unit tests: 3D Coordinate Utah/sEEG Mapping & Perceiver Subject Calibration."""

from __future__ import annotations

import torch

from neuroflow.cross_subject import build_t15_utah_3d_coords_512
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    PerceiverCoordReadIn,
)


def test_t15_utah_3d_coords_and_perceiver_4d_subband_calibration() -> None:
    utah_coords = build_t15_utah_3d_coords_512()
    assert utah_coords.shape == (512, 4)
    # First 256 are tx (subband 3), second 256 are sbp (subband 4) at identical 3D positions
    assert float(utah_coords[0, 3]) == 3.0
    assert float(utah_coords[256, 3]) == 4.0
    assert float(abs(utah_coords[0, 0] - utah_coords[256, 0])) < 1e-6

    cfg = CausalFrontendConfig(
        in_features=64, num_days=1, d_model=64, n_heads=4, n_layers=2, cond_dim=64, dropout=0.0
    )
    read_in = PerceiverCoordReadIn(
        out_features=64,
        num_latents=12,
        latent_dim=48,
        n_heads=4,
        num_subbands=8,
        channel_drop_prob=0.20,
        dropout=0.0,
    )
    fe = CausalMultimodalFrontend(cfg, read_in=read_in).eval()

    # Unseen sEEG subject with 135 channels (45 bipolar pairs x 3 subbands) + 4D coords
    x_seeg = torch.randn(1, 16, 135)
    coords_135 = torch.zeros((135, 4), dtype=torch.float32)
    coords_135[:, :3] = torch.randn(135, 3) * 0.4
    coords_135[:45, 3] = 0.0
    coords_135[45:90, 3] = 1.0
    coords_135[90:, 3] = 2.0
    d0 = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        out_0shot = fe.forward_batch(x_seeg, d0, channel_coords_nc=coords_135, modality_id=1)

    # Enable subject calibration: step-0 output MUST bit-match pure 0-shot output!
    cal_params = read_in.enable_subject_calibration(n_channels=135)
    assert len(cal_params) == 6
    with torch.no_grad():
        out_cal0 = fe.forward_batch(x_seeg, d0, channel_coords_nc=coords_135, modality_id=1)
        assert torch.max(torch.abs(out_0shot.cond_50hz - out_cal0.cond_50hz)).item() < 1e-6
        st = fe.init_state(batch_size=1)
        step_conds = [
            fe.step(x_seeg[:, t], d0, st, channel_coords_nc=coords_135, modality_id=1).cond_50hz
            for t in range(16)
        ]
        diff = torch.max(torch.abs(torch.stack(step_conds, dim=1) - out_cal0.cond_50hz)).item()
        assert diff < 1e-5
