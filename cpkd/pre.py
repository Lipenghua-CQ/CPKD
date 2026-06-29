import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error

from stu_model import MultiExpertModel
from dataloader import BatteryDataset, load_test_files


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = get_device()

TEST_FOLDER  = "../test_data"
SCALER_PATH  = "../scalers.pkl"
CKPT_PATH = "../student_best.pth"

FILE_NAMES = [
    "1108.csv",
    "1075.csv",
    "1095.csv",
]

test_data_dict = load_test_files(
    folder_path=TEST_FOLDER,
    file_names=FILE_NAMES,
    scaler_path=SCALER_PATH,
    window_size=10
)


model = MultiExpertModel(
    input_channels=3,
    output_channels=1,
    hidden_size=32,
    output_steps=1,
    num_experts=3
).to(device)

try:
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
except TypeError:
    state = torch.load(CKPT_PATH, map_location="cpu")

if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]

model.load_state_dict(state, strict=False)
model.to(device)
model.eval()

HISTORY_WINDOWS = 10

results = {}

with torch.no_grad():
    for battery_id, (features, labels, scaler) in test_data_dict.items():
        dataset = BatteryDataset(features, labels)
        loader  = DataLoader(dataset, batch_size=32, shuffle=False)

        all_targets        = []
        all_recursive_preds = []
        step_times         = []
        total_test_time    = 0.0
        total_steps        = 0

        input_buffer = torch.tensor(features[0:1], dtype=torch.float32, device=device)

        for inputs, targets in loader:
            inputs  = inputs.to(device, dtype=torch.float32)
            targets = targets.to(device)

            recursive_batch_preds = []

            for i in range(inputs.size(0)):
                start_time = time.time()

                hist     = input_buffer[-HISTORY_WINDOWS:]
                pred     = model(hist, mode="prediction")
                pred_val = float(pred.detach().cpu().reshape(-1)[0])

                step_time = (time.time() - start_time) * 1000.0

                recursive_batch_preds.append(pred_val)

                new_input    = inputs[i].unsqueeze(0)
                input_buffer = torch.cat([input_buffer, new_input], dim=0)

                total_test_time += step_time
                total_steps     += 1
                step_times.append(step_time)

            all_recursive_preds.extend(recursive_batch_preds)
            all_targets.extend(targets.detach().cpu().numpy().flatten())

        avg_time   = total_test_time / total_steps if total_steps > 0 else 0.0
        time_var   = float(np.var(step_times)) if step_times else 0.0

        preds_norm   = np.array(all_recursive_preds, dtype=np.float32)
        targets_norm = np.array(all_targets,          dtype=np.float32)

        rmse = float(np.sqrt(mean_squared_error(targets_norm, preds_norm)))

        results[battery_id] = {
            "RMSE": rmse,
            "Avg_Test_Time_Per_Step_ms": avg_time,
        }

total_params = sum(p.numel() for p in model.parameters())
print(f"Model Parameters: {total_params/1e6:.4f} M  ({total_params:,})")

print("\nTest Results:")
for battery_id, metrics in results.items():
    print(f"  {battery_id}: RMSE = {metrics['RMSE']:.6f}  |  Avg Time = {metrics['Avg_Test_Time_Per_Step_ms']:.2f} ms")