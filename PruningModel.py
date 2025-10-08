import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from DogCatClassification import train_model, SimpleCNN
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

def remove_pruning_reparametrization(model):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.remove(module, "weight")  # Loại bỏ _mask và _pruned
    return model

# Fine-tuning sau khi pruning
def fine_tune_pruned_model(model, train_loader, optimizer, criterion, device, num_epochs=2):
    model = prune_model(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # Giảm learning rate khi fine-tuning
    train_model(model, train_loader, test_loader, optimizer, criterion, device, num_epochs)

if __name__ == "__main__":
    # Tải mô hình đã huấn luyện
    model = SimpleCNN()
    model = model.load_state_dict(torch.load("/kaggle/working/dog_cat_model.pth"))
    
    # Giả lập DataLoader và optimizer
    transform = transforms.Compose([
        transforms.Resize((64, 64)),    
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    train_dataset = DogCatDataset(transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)   
    test_dataset = DogCatDataset(mode='test', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Fine-tuning sau khi pruning
    fine_tune_pruned_model(model, train_loader, test_loader, optimizer, criterion, torch.device("cpu"))
    torch.save(model.state_dict(), "/kaggle/working/dog_cat_model_pruned.pth")
