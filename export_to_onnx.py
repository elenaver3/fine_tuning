import torch
import timm
import os
from pathlib import Path

def load_model(model_path, num_classes):
    """
    Load a pre-trained model from a checkpoint.
    
    Args:
        model_path (str): Path to the saved model checkpoint
        num_classes (int): Number of output classes
        
    Returns:
        torch.nn.Module: Loaded model in evaluation mode
    """
    print(f"Loading model from {model_path}...")
    
    # Initialize the model with the same architecture
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=num_classes)
    
    # Load the saved weights
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Handle DataParallel or DistributedDataParallel models
    if all(k.startswith('module.') for k in state_dict):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    # Load state dict
    model.load_state_dict(state_dict)
    model.eval()
    return model

def export_to_onnx(model_path, onnx_path, img_size=224, num_classes=3, opset_version=17):
    """
    Export a PyTorch model to ONNX format.
    
    Args:
        model_path (str): Path to the saved PyTorch model
        onnx_path (str): Path to save the ONNX model
        img_size (int): Input image size (height/width)
        num_classes (int): Number of output classes
        opset_version (int): ONNX opset version to use
    """
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(onnx_path) or '.', exist_ok=True)
    
    # Load the model
    model = load_model(model_path, num_classes)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    # Export the model
    print(f"Exporting model to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        }
    )
    
    print(f"✅ Model successfully exported to {onnx_path}")

if __name__ == "__main__":
    # Configuration - update these paths as needed
    MODEL_PATH = "models/vit_small_patch16_224.pt"  # Path to your saved model
    ONNX_PATH = "models/vit_small_patch16_224.onnx"  # Output ONNX path
    IMG_SIZE = 224  # Input image size
    NUM_CLASSES = 3  # Number of output classes
    OPSET_VERSION = 17  # ONNX opset version
    
    export_to_onnx(
        model_path=MODEL_PATH,
        onnx_path=ONNX_PATH,
        img_size=IMG_SIZE,
        num_classes=NUM_CLASSES,
        opset_version=OPSET_VERSION
    )
