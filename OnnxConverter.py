import torch
import torch.onnx
import onnx

def export_to_onnx(model, filename="/kaggle/working/model.onnx"):
    model.eval()  # Chuyển mô hình về chế độ inference
    dummy_input = torch.randn(1, 3, 64, 64).to("cpu")  # Input giả lập
    torch.onnx.export(model, dummy_input, filename)
    print(f"Model đã được xuất sang ONNX: {filename}")

if __name__ == "__main__":
    # Tải mô hình đã huấn luyện
    model = torch.load("/kaggle/working/dog_cat_model.pth")
    export_to_onnx(model)
