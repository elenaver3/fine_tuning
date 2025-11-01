import os
import argparse
from typing import List, Dict, Union

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
from torchvision import transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def load_labels(labels_path: str) -> List[str]:
    with open(labels_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def build_preprocess(img_size: int):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])

def infer_image(
    img: Image.Image, 
    sess: ort.InferenceSession, 
    preprocess, 
    labels: List[str], 
    top_k: int = 3
) -> Dict[str, float]:
    try:
        # Input validation
        if not isinstance(img, Image.Image):
            raise ValueError("Input must be a PIL Image")
            
        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        # Preprocess image
        x = preprocess(img)
        x = x.unsqueeze(0)  # Add batch dimension
        
        # Get input name from the model
        input_name = sess.get_inputs()[0].name
        
        # Run inference
        logits = sess.run(None, {input_name: x.numpy()})[0]
        
        # Process output
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()[0]
        
        # Get top-k predictions
        top_k = min(top_k, len(labels))
        top_indices = np.argpartition(probs, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(probs[top_indices])][::-1]
        
        # Return as dictionary with formatted probabilities
        return {
            labels[i]: float(probs[i])
            for i in top_indices
        }
            
    except Exception as e:
        return {"Error": f"Ошибка классификации: {str(e)}"}

def main():
    st.set_page_config(
        page_title="Классификатор животных",
        layout="wide"
    )
    
    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default="models/vit_small_patch16_224.onnx",
                       help="Path to ONNX model (default: models/vit_small_patch16_224.onnx)")
    parser.add_argument("--labels", type=str, default="models/labels.txt",
                       help="Path to labels.txt (default: models/labels.txt)")
    parser.add_argument("--img_size", type=int, default=224,
                       help="Input image size (default: 224)")
    args = parser.parse_args()
    
    # Initialize session state
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
        st.session_state.model = None
        st.session_state.labels = []
        st.session_state.preprocess = None
    
    # Load model
    if not st.session_state.model_loaded:
        try:
            if not os.path.exists(args.onnx):
                st.error(f"ONNX model not found at: {args.onnx}")
                st.stop()
            if not os.path.exists(args.labels):
                st.error(f"Labels file not found at: {args.labels}")
                st.stop()
                
            with st.spinner("Загрузка модели..."):
                providers = ["CPUExecutionProvider"]
                st.session_state.model = ort.InferenceSession(args.onnx, providers=providers)
                st.session_state.labels = load_labels(args.labels)
                st.session_state.preprocess = build_preprocess(args.img_size)
                st.session_state.model_loaded = True
                st.success("Модель загружена успешно!")
                
        except Exception as e:
            st.error(f"Ошибка загрузки модели: {str(e)}")
            st.stop()
    
    # App title and description
    st.title("Классификатор животных")
    st.markdown("Загрузите изображение для классификации: лиса, коала или медведь.")
    
    # File uploader
    uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])
    
    # Display results
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if uploaded_file is not None:
            try:
                # Display the uploaded image
                image = Image.open(uploaded_file)
                st.image(image, caption="Загруженное изображение", use_container_width=True)
                
                # Make prediction
                with st.spinner("Классификация..."):
                    result = infer_image(
                        image, 
                        st.session_state.model, 
                        st.session_state.preprocess, 
                        st.session_state.labels
                    )
                
                # Display results
                with col2:
                    st.subheader("Результаты классификации")
                    
                    if "Error" in result:
                        st.error(result["Error"])
                    else:
                        for label, prob in result.items():
                            st.metric(
                                label=label,
                                value=f"{prob*100:.1f}%",
                                delta=None
                            )
                            
                            st.progress(float(prob))
                            
            except UnidentifiedImageError:
                st.error("Загруженный файл не является изображением.")
            except Exception as e:
                st.error(f"Произошла ошибка: {str(e)}")

if __name__ == "__main__":
    main()
