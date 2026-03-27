import pandas as pd
import torch
from torch.utils.data import Dataset


PGS_FEATURES = [
    "Ext",
    "AgeSmk",
    "CigDay",
    "DrnkWk",
    "SmkInit",
    "MVP_AUD",
    "MVP_AUDITC",
    "MVP_GAD",
    "MVP_MAXALC",
    "MVP_PAU",
    "HATOUM_ADD",
]

OTHER_FEATURES = ["SEX", "CONTROL"]


def to_tensor(data):
    return torch.from_numpy(data.to_numpy())


class COGA(Dataset):
    def __init__(self, filepath, subset="train", use_pgs=True, transform=None):
        self.use_pgs = use_pgs
        data = pd.read_csv(filepath)

        # The learning file stores both train and validation subsets.
        if subset == "train":
            self.data = data[data["subset"] == "train"]
        elif subset == "val":
            self.data = data[data["subset"] == "test"]
        else:
            self.data = data

        self.pgs = to_tensor(self.data[PGS_FEATURES]).float()
        self.other = to_tensor(self.data[OTHER_FEATURES]).float()
        self.y = to_tensor(self.data["y"]).long()
        self.groups = to_tensor(self.data["group"])
        self.iids = to_tensor(self.data["iid"])
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        if self.use_pgs:
            sample = (
                self.pgs[index],
                self.other[index],
                self.y[index],
                self.groups[index],
                self.iids[index],
            )
        else:
            sample = (
                self.other[index],
                self.y[index],
                self.groups[index],
                self.iids[index],
            )

        if self.transform:
            sample = self.transform(sample)

        return sample

    def get_pgs_names(self):
        return PGS_FEATURES
