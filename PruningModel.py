import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from DogCatClassification import train_model
from Data_process import DogCatDataset


# Hàm pruning cho các lớp Conv2d và Linear
def prune_model(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            prune.ln_structured()
            prune.ln_structured(module, name="weight", amount=0.3)  # Prune 30% trọng số
            print(f"Pruned {name}")
        if isinstance(module, nn.Linear):
            prune.ln_structured(module, name="weight", amount=0.3)  # Prune 30% trọng số
            print(f"Pruned {name}")
    
    return model

# Fine-tuning sau khi pruning
def fine_tune_pruned_model(model, train_loader, optimizer, criterion, device, num_epochs=2):
    model = prune_model(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # Giảm learning rate khi fine-tuning
    train_model(model, train_loader, optimizer, criterion, device, num_epochs)

if __name__ == "__main__":
    # Tải mô hình đã huấn luyện
    model = torch.load("/kaggle/working/dog_cat_model.pth")
    
    # Giả lập DataLoader và optimizer
    train_loader = None  # Tạo DataLoader tùy ý
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Fine-tuning sau khi pruning
    fine_tune_pruned_model(model, train_loader, optimizer, criterion, torch.device("cpu"))
    torch.save(model.state_dict(), "/kaggle/working/dog_cat_model_pruned.pth")
