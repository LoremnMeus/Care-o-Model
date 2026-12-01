from __future__ import annotations

from torch.utils.data import Dataset

from careo.data.synthetic import SyntheticClinic


class SyntheticTrajectoryDataset(Dataset):
    def __init__(
        self,
        clinic: SyntheticClinic,
        length: int,
        prefix_len: int = 6,
        heldout: int = 12,
    ) -> None:
        self.clinic = clinic
        self.length = length
        self.prefix_len = prefix_len
        self.heldout = heldout

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        del index
        batch = self.clinic.sample_batch(1, self.prefix_len, self.heldout)
        return {key: value.squeeze(0) for key, value in batch.items()}
