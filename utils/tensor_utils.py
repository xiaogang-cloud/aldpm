import torch


def build_state_tensor(state, device):
    return {
        "gpu_usage": torch.as_tensor(state["gpu_usage"], dtype=torch.float32, device=device).unsqueeze(0),
        "memory_usage": torch.as_tensor(state["memory_usage"], dtype=torch.float32, device=device).unsqueeze(0),
        "bandwidth": torch.as_tensor(state["bandwidth"], dtype=torch.float32, device=device).unsqueeze(0),
        "queue_length": torch.as_tensor(state["queue_length"], dtype=torch.float32, device=device).unsqueeze(0),
        "load_history": torch.as_tensor(state["load_history"], dtype=torch.float32, device=device).unsqueeze(0),
        "performance_matrix": torch.as_tensor(state["performance_matrix"], dtype=torch.float32, device=device).unsqueeze(0),
        "model_candidates": torch.as_tensor(state["model_candidates"], dtype=torch.float32, device=device).unsqueeze(0),
        "pressure": torch.as_tensor(state["pressure"], dtype=torch.float32, device=device).unsqueeze(0),
    }
