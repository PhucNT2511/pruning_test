# pruning_with_torch_pruning.py
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch_pruning as tp

from DogCatClassification import SimpleCNN, train_model
from Data_process import DogCatDataset
import torchvision.transforms as transforms

# ---------- param reduction helpers ----------
def total_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def print_param_reduction(orig_total, model, prefix=""):
    cur_total = total_trainable_params(model)
    reduction_pct = (1 - cur_total / orig_total) * 100 if orig_total > 0 else 0.0
    print(f"{prefix} Trainable params: {cur_total:,} ({reduction_pct:.2f}% reduced from {orig_total:,})")
    return cur_total, reduction_pct


def benchmark_latency(model, device, input_size=(1,3,64,64), n_warmup=10, n_run=50):
    model.eval().to(device)
    inp = torch.randn(input_size).to(device)
    # warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(inp)
    # timed runs
    torch.cuda.synchronize() if device.type == 'cuda' else None
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_run):
            _ = model(inp)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    t1 = time.time()
    latency_ms = (t1 - t0) / n_run * 1000.0
    return latency_ms

def rebuild_fc_layer(model, example_input, device):
    """Tự động rebuild layer FC sau Conv layers để tránh mismatch shape."""
    model.eval()
    with torch.no_grad():
        example_input = example_input.to(device)
        out = model.forward_until_conv(example_input)
    new_in_features = out.view(1, -1).size(1)
    old_out_features = model.fc1.out_features
    model.fc1 = nn.Linear(new_in_features, old_out_features).to(device)
    print(f"[INFO] Rebuilt fc1: in_features={new_in_features}, out_features={old_out_features}")
    return model

# ---------- main iterative prune pipeline ----------

def iterative_prune_with_tp(model, example_input, train_loader, test_loader,
                             device,
                             target_sparsity=0.5,
                             iterative_steps=10,
                             finetune_epochs_per_step=5,
                             lr=1e-4,
                             ignored_layers=None):
    """
    model: nn.Module (already loaded with weights)
    example_input: a tensor or tuple used for building DepGraph, e.g. torch.randn(1,3,64,64)
    """
    model.to(device)
    # report before
    orig_total_params = total_trainable_params(model)
    print(f"[INFO] Baseline trainable params: {orig_total_params:,}")

    model = rebuild_fc_layer(model, example_input, device)
    ignored_layers = [model.fc1, model.fc2]    

    try:
        orig_latency = benchmark_latency(model, device)
        print(f"Latency before: {orig_latency:.2f} ms")
    except Exception as e:
        print("Latency benchmark skipped (device issue):", e)

    # Prepare pruner
    # importance: L2 norm (p=2) per filter
    importance = tp.importance.MagnitudeImportance(p=2)
    # pruning_ratio (global target) will be split across iterative_steps by pruner
    # pruner = tp.pruner.MagnitudePruner đã test
    pruner = tp.pruner.StructuredPruner(
        model=model,
        example_inputs=example_input,
        importance=importance,
        pruning_ratio=target_sparsity,
        iterative_steps=iterative_steps,
        ignored_layers=ignored_layers,
        round_to=1  # round channels to multiple of 1 (no special rounding)
    )

    print("Starting iterative pruning...")
    for step in range(iterative_steps):
        print(f"\n=== Iteration {step+1}/{iterative_steps} ===")

        # pruner.step(interactive=True) yields groups that can be pruned this iteration.
        # each group has a .prune() method (high-level pruners handle physically removing params & updating graph)
        for group in pruner.step(interactive=True):
            # group is an object representing a prunable group; execute its prune()
            # NOTE: docs warn groups must be handled sequentially
            print("Pruning group:", group)
            group.prune()

        cur_total, reduction_pct = print_param_reduction(orig_total_params, model, prefix=f"[After iter {step+1}]")

        # Rebuild fc1 layer sau mỗi bước prune để tránh shape mismatch
        model = rebuild_fc_layer(model, example_input, device)

        # Fine-tune shortly to recover accuracy
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        # Use your train_model function; ensure it supports given signature
        train_model(model, train_loader, test_loader, optimizer, criterion, device, num_epochs=finetune_epochs_per_step)
        latency = benchmark_latency(model, device)
        print(f"Latency after iter {step+1}: {latency:.2f} ms")
        
    # Final stats
    cur_total, reduction_pct = print_param_reduction(orig_total_params, model, prefix="\nFinal")
    try:
        final_latency = benchmark_latency(model, device)
        print(f"Latency after: {final_latency:.2f} ms (delta {final_latency - orig_latency:.2f} ms)")
    except Exception as e:
        print("Latency benchmark skipped (device issue):", e)

    return model

def seed_everything(seed=42):
    import random, os
    import numpy as np
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

# ---------- usage ----------
if __name__ == "__main__":
    seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create model and load weights
    model = SimpleCNN()
    model.load_state_dict(torch.load("/kaggle/working/dog_cat_model.pth", map_location=device))
    model.to(device)

    transform = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    train_dataset = DogCatDataset(transform=transform, mode='train')
    test_dataset = DogCatDataset(transform=transform, mode='test')
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # example input for DepGraph (must be on cpu, torch-pruning builds graph by running model once)
    example_inputs = torch.randn(1,3,64,64).to(device)
    
    pruned_model = iterative_prune_with_tp(
        model=model,
        example_input=example_inputs,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        target_sparsity=0.9,  # target 90% sparsity
        iterative_steps=10,
        finetune_epochs_per_step=10,
        lr=1e-4
    )

    # Save pruned model
    torch.save(pruned_model.state_dict(), "/kaggle/working/dog_cat_model_tp_pruned.pth")
