import torch
import torch.nn as nn
from torchvision import models
import os

# ===================== 保留LSTM的版本 =====================
class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        resnet = models.resnet18(weights=None)  # 修复deprecation warning
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Sequential(
            nn.Linear(128, 64), 
            nn.ReLU(), 
            self.dropout, 
            nn.Linear(64, 3)
        )

    def forward(self, x):
        b, s, c, h, w = x.size()
        
        # 使用reshape确保内存连续
        x = x.reshape(b * s, c, h, w)
        feat = self.features(x)
        feat = feat.reshape(b * s, 512)
        feat = feat.reshape(b, s, 512)
        
        # LSTM处理
        lstm_out, _ = self.lstm(feat)
        
        # 取最后时间步
        last = lstm_out[:, -1:, :].reshape(b, 128)
        
        return self.fc(last)


WEIGHTS_PATH = "weights/model_epoch06_best.pth"
SAVE_PATH = "weights/best_e2e_final.onnx"

def export():
    device = torch.device("cpu")
    
    print(f"📦 加载权重: {WEIGHTS_PATH}")
    model = E2EModel()
    
    if not os.path.exists(WEIGHTS_PATH):
        print(f"❌ 找不到权重文件")
        return
    
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    dummy_input = torch.randn(1, 5, 3, 224, 224, device=device)
    
    print("🧪 测试PyTorch推理...")
    with torch.no_grad():
        output = model(dummy_input)
        print(f"   输出形状: {output.shape}, 值: {output[0].tolist()}")
    
    print(f"🚀 导出 ONNX (使用默认Opset版本)...")
    
    try:
        # 🔧 关键改动：不指定opset_version，让PyTorch自己选
        # 🔧 关键改动：禁用dynamic_axes，固定batch_size=1
        torch.onnx.export(
            model,
            dummy_input,
            SAVE_PATH,
            export_params=True,
            opset_version=None,  # 让PyTorch自动选择（会是18）
            do_constant_folding=True,
            input_names=['frames_sequence'],
            output_names=['control_actions'],
            # 🔧 移除dynamic_axes，固定所有维度
            verbose=False
        )
        print(f"✅ 导出成功: {os.path.abspath(SAVE_PATH)}")
        
        # 验证ONNX
        print("🔍 验证ONNX结构...")
        import onnx
        onnx_model = onnx.load(SAVE_PATH)
        onnx.checker.check_model(onnx_model)
        print(f"✅ ONNX验证通过，使用Opset {onnx_model.opset_import[0].version}")
        
        # 测试ONNX推理
        print("🧪 测试ONNX推理...")
        import onnxruntime as ort
        session = ort.InferenceSession(SAVE_PATH, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        test_input = dummy_input.numpy()
        onnx_output = session.run(None, {input_name: test_input})[0]
        print(f"   ONNX输出: {onnx_output[0].tolist()}")
        
        # 对比
        diff = abs(output.numpy() - onnx_output).max()
        print(f"   PyTorch vs ONNX 最大差异: {diff:.6f}")
        
        if diff < 1e-3:
            print("✅ ONNX推理验证通过！模型可用！")
            return True
        else:
            print(f"⚠️  输出差异: {diff}")
            return False
        
    except Exception as e:
        print(f"❌ 导出或验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = export()
    if not success:
        print("\n" + "="*50)
        print("如果上面失败，尝试替代方案...")
        print("="*50)