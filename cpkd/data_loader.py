import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BatteryDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels   = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.features[idx])
        y = torch.FloatTensor(self.labels[idx])
        return x, y


def load_test_files(folder_path,
                    file_names,
                    scaler_path,
                    window_size=10):

    with open(scaler_path, "rb") as f:
        scalers = pickle.load(f)
    var_scaler  = scalers["var_scaler"]
    area_scaler = scalers["area_scaler"]
    cap_scaler  = scalers["cap_scaler"]

    test_data_dict = {}

    for fname in file_names:
        csv_path = os.path.join(folder_path, fname)
        df = pd.read_csv(csv_path)

        var_norm  = var_scaler.transform(df.iloc[:, 1].values.reshape(-1, 1))
        area_norm = area_scaler.transform(df.iloc[:, 2].values.reshape(-1, 1))
        cap_norm  = cap_scaler.transform(df.iloc[:, 3].values.reshape(-1, 1))

        features, labels = [], []

        for j in range(window_size, len(df)):
            feature = np.column_stack([
                var_norm [j - window_size:j].flatten(),
                area_norm[j - window_size:j].flatten(),
                cap_norm [j - window_size:j].flatten(),
            ])
            label = cap_norm[j]
            features.append(feature)
            labels.append(label)

        features = np.array(features)
        labels   = np.array(labels)

        battery_id = os.path.splitext(fname)[0]
        test_data_dict[battery_id] = (features, labels, cap_scaler)

    return test_data_dict


# if __name__ == "__main__":
#     TEST_FOLDER  = "../test_data"
#     SCALER_PATH  = "../scalers.pkl"
#     FILE_NAMES   = ["1108.csv", "1075.csv", "1095.csv"]

#     test_data_dict = load_test_files(TEST_FOLDER, FILE_NAMES, SCALER_PATH, window_size=10)

#     for battery_id, (features, labels, _) in test_data_dict.items():
#         dataset = BatteryDataset(features, labels)
#         loader  = DataLoader(dataset, batch_size=32, shuffle=False)
#         print(f"{battery_id}: {len(dataset)} samples, {len(loader)} batches")