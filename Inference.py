import torch
import time

import onnxruntime as ort ### load thêm cả onnxruntime-gpu để thay đổi version chạy được trên gpu

from DogCatClassification import SimpleCNN
from OnnxConverter import export_to_onnx

# Đo thời gian inference của mô hình PyTorch
def measure_inference_time_pytorch(model, device):
    model.eval()  # Chuyển mô hình về chế độ inference
    dummy_input = torch.randn(1, 3, 64, 64).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        model(dummy_input)
    end_time = time.time()
    
    return end_time - start_time

# Đo thời gian inference của mô hình ONNX
def measure_inference_time_onnx(model, device):
    dummy_input = torch.randn(1, 3, 64, 64).to(device)
    
    start_time = time.time()
    session = ort.InferenceSession("/kaggle/working/model.onnx")
    ort_inputs = {session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    session.run(None, ort_inputs)
    end_time = time.time()
    
    return end_time - start_time

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Tải mô hình PyTorch và đo thời gian inference
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("/kaggle/working/dog_cat_model.pth"))
    
    time_pytorch = measure_inference_time_pytorch(model, device)
    print(f"Thời gian inference với PyTorch: {time_pytorch:.6f} giây")
    
    # Đo thời gian inference với ONNX
    time_onnx = measure_inference_time_onnx(model, device)
    print(f"Thời gian inference với ONNX: {time_onnx:.6f} giây")
    
    # Pruning và fine-tuning (nếu cần)
    # Lưu ý: Đo thời gian cho mô hình đã pruning và fine-tuning theo cách tương tự
