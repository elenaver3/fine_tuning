# Сравнение моделей для классификации животных

## Содержание
1. [Настройка окружения](#1-настройка-окружения)
2. [Конфигурация эксперимента](#2-конфигурация-эксперимента)
3. [Подготовка данных](#3-подготовка-данных)
4. [Создание и настройка моделей](#4-создание-и-настройка-моделей)
5. [Обучение и валидация](#5-обучение-и-валидация)
6. [Визуализация результатов](#6-визуализация-результатов)
7. [Анализ и выводы](#7-анализ-и-выводы)
8. [Экспорт модели](#8-экспорт-модели)

## 1. Настройка окружения

### Установка зависимостей
```bash
# Создаем виртуальное окружение
python -m venv .venv
.venv\Scripts\activate

# Устанавливаем зависимости
pip install torch torchvision timm matplotlib seaborn scikit-learn optuna
```

### Импорт библиотек
```python
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

import timm
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

# Для воспроизводимости
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

## 2. Конфигурация эксперимента

```python
class Config:
    # Пути
    data_dir = Path("../data/raw")
    output_dir = Path("../models")
    figures_dir = Path("../reports/figures")
    
    # Параметры данных
    img_size = 224
    batch_size = 32
    num_workers = 2
    val_split = 0.2
    
    # Параметры обучения
    epochs = 20
    lr = 3e-4
    weight_decay = 1e-4
    
    # Выбор моделей для сравнения
    models = [
        "convnext_tiny",  # Современная CNN-архитектура
        "vit_small_patch16_224"  # Трансформерная архитектура
    ]
    
    # Параметры замораживания
    freeze_epochs = 5  # Количество эпох с замороженными слоями
    unfreeze_ratio = 0.3  # Доля размораживаемых слоев
    
    # Параметры оптимизатора
    optimizer = 'adamw'  # 'adamw' или 'sgd'
    scheduler = 'cosine'  # 'cosine', 'onecycle' или None
    
    # Ранняя остановка
    early_stop_patience = 5  # Количество эпох без улучшения для ранней остановки
    
    # Создаем директории, если их нет
    def __init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

# Инициализация конфигурации
cfg = Config()
```

## 3. Подготовка данных

### Аугментация и загрузка данных

```python
def build_transforms(img_size, is_training=False):
    """
    Создает набор преобразований для аугментации и нормализации изображений.
    
    Аргументы:
        img_size (int): Размер изображения (квадратный)
        is_training (bool): Если True, применяются аугментации для обучения
        
    Возвращает:
        transforms.Compose: Набор преобразований
    """
    if is_training:
        # Аугментации для обучающей выборки
        transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ])
            re_mode='pixel',
            re_count=1,
        )
    else:
        # Преобразования для валидации
        transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ])
    return transform

def prepare_dataloaders(cfg):
    # Загружаем данные
    train_transform = build_transforms(cfg.img_size, is_training=True)
    val_transform = build_transforms(cfg.img_size, is_training=False)
    
    # Создаем датасеты
    full_dataset = datasets.ImageFolder(root=cfg.data_dir, transform=train_transform)
    
    # Разделяем на обучающую и валидационную выборки
    val_size = int(len(full_dataset) * cfg.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    
    # Меняем трансформации для валидационной выборки
    val_dataset.dataset.transform = val_transform
    
    # Создаем загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, full_dataset.class_to_idx

# Загружаем данные
train_loader, val_loader, class_to_idx = prepare_dataloaders(cfg)
```

## 4. Модели и обучение

### Функция для создания модели

```python
def create_model(model_name, num_classes, pretrained=True):
    """
    Создает модель с предобученными весами и заменяет головной классификатор.
    
    Аргументы:
        model_name (str): Название модели из библиотеки timm
        num_classes (int): Количество классов классификации
        pretrained (bool): Загружать ли предобученные веса ImageNet
        
    Возвращает:
        torch.nn.Module: Модель с замороженными слоями и новым классификатором
    """
    print(f"\nСоздание модели: {model_name}")
    
    # Создаем модель с предобученными весами
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes
    )
    
    # Заменяем голову модели
    in_features = model.get_classifier().in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes)
    )
    
    return model

# Функция для замораживания/размораживания слоев
def set_parameter_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad = requires_grad
    return model

# Функция для размораживания части модели
def unfreeze_layers(model, unfreeze_ratio=0.3):
    # Получаем все слои, которые можно разморозить
    layers = []
    for name, module in model.named_children():
        if name != 'fc':  # Пропускаем последний слой
            layers.append(module)
    
    # Вычисляем количество слоев для размораживания
    num_unfrozen = max(1, int(len(layers) * unfreeze_ratio))
    
    # Размораживаем последние N слоев
    for layer in layers[-num_unfrozen:]:
        for param in layer.parameters():
            param.requires_grad = True
    
    return model
```

## 5. Обучение и валидация

### Функции для обучения

```python
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in tqdm(dataloader, desc="Training"):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Validating"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    val_loss = running_loss / len(dataloader.dataset)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc, all_preds, all_labels
```

## 6. Визуализация результатов

```python
def plot_training_history(history, model_name, cfg):
    plt.figure(figsize=(12, 5))
    
    # График потерь
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # График точности
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / f'training_history_{model_name}.png')
    plt.show()

def plot_confusion_matrix(all_labels, all_preds, class_names, model_name, cfg):
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / f'confusion_matrix_{model_name}.png')
    plt.show()
```

## 7. Основной цикл обучения

```python
def train_model(model_name, cfg):
    """
    Обучает модель с заданными параметрами.
    
    Аргументы:
        model_name (str): Название модели для обучения
        cfg (Config): Конфигурация эксперимента
        
    Возвращает:
        dict: Словарь с результатами обучения
    """
    print(f"\n{'='*50}")
    print(f"Обучение модели: {model_name}")
    print(f"{'='*50}")
    
    # Устройство для обучения (GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используемое устройство: {device}")
    
    # Загрузка данных
    train_loader, val_loader, class_names = get_data_loaders(cfg)
    
    # Создание модели
    model = create_model(model_name, len(class_names)).to(device)
    
    # Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    
    # История обучения
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    # Фаза 1: Замороженный бэкбон
    print("\nФаза 1: Обучение только головы")
    
    # Замораживаем все слои
    for param in model.parameters():
        param.requires_grad = False
    
    # Размораживаем головной классификатор
    for name, param in model.named_parameters():
        if any(key in name.lower() for key in ['head', 'fc', 'classifier']):
            param.requires_grad = True
    
    # Настройка оптимизатора
    optimizer = configure_optimizer(model, cfg)
    scheduler = configure_scheduler(optimizer, cfg, len(train_loader))
    
    # Обучение с замороженным бэкбоном
    best_val_acc = 0.0
    best_model = None
    early_stop_counter = 0
    
    for epoch in range(cfg.freeze_epochs):
        # Обучение
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.freeze_epochs}"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if scheduler:
                scheduler.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # Валидация
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        train_loss = train_loss / len(train_loader.dataset)
        train_acc = 100. * correct / total
        
        # Сохранение истории
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch: {epoch+1:02d}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Проверка на улучшение точности
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict()
            early_stop_counter = 0
            
            # Сохранение лучшей модели
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_to_idx': {name: i for i, name in enumerate(class_names)}
            }, cfg.output_dir / f"{model_name}_best.pth")
        else:
            early_stop_counter += 1
            
        # Ранняя остановка
        if early_stop_counter >= cfg.early_stop_patience:
            print(f"Ранняя остановка на эпохе {epoch+1}")
            break
    
    # Фаза 2: Размораживание части бэкбона
    print("\nФаза 2: Тонкая настройка части бэкбона")
    
    # Размораживаем часть слоев
    unfreeze_model_layers(model, cfg.unfreeze_ratio)
    
    # Переконфигурируем оптимизатор
    optimizer = configure_optimizer(model, cfg)
    scheduler = configure_scheduler(optimizer, cfg, len(train_loader))
    
    # Продолжаем обучение
    for epoch in range(cfg.freeze_epochs, cfg.epochs):
        # Обучение
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if scheduler:
                scheduler.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # Валидация
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        train_loss = train_loss / len(train_loader.dataset)
        train_acc = 100. * correct / total
        
        # Сохранение истории
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch: {epoch+1:02d}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Проверка на улучшение точности
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict()
            early_stop_counter = 0
            
            # Сохранение лучшей модели
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_to_idx': {name: i for i, name in enumerate(class_names)}
            }, cfg.output_dir / f"{model_name}_best.pth")
        else:
            early_stop_counter += 1
            
        # Ранняя остановка
        if early_stop_counter >= cfg.early_stop_patience:
            print(f"Ранняя остановка на эпохе {epoch+1}")
            break
    
    # Загружаем лучшие веса
    if best_model is not None:
        model.load_state_dict(best_model)
    
    # Финальная валидация
    val_loss, val_acc = validate(model, val_loader, criterion, device)
    print(f"\nФинальная точность на валидации: {val_acc:.2f}%")
    
    # Сохранение истории обучения
    history['best_val_acc'] = best_val_acc
    
    return model, history

def validate(model, val_loader, criterion, device):
    """Выполняет валидацию модели."""
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    val_loss = val_loss / len(val_loader.dataset)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc

def configure_optimizer(model, cfg):
    """Настраивает оптимизатор."""
    # Собираем обучаемые параметры
    params = [p for p in model.parameters() if p.requires_grad]
    
    if cfg.optimizer.lower() == 'sgd':
        optimizer = optim.SGD(
            params,
            lr=cfg.lr,
            momentum=0.9,
            weight_decay=cfg.weight_decay
        )
    else:  # По умолчанию AdamW
        optimizer = optim.AdamW(
            params,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay
        )
    
    return optimizer

def configure_scheduler(optimizer, cfg, steps_per_epoch):
    """Настраивает планировщик скорости обучения."""
    if cfg.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cfg.epochs * steps_per_epoch
        )
    elif cfg.scheduler == 'onecycle':
        scheduler = OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            steps_per_epoch=steps_per_epoch,
            epochs=cfg.epochs,
            pct_start=0.3
        )
    else:
        scheduler = None
    
    return scheduler

def unfreeze_model_layers(model, unfreeze_ratio):
    """Размораживает часть слоев модели."""
    # Получаем все параметры, которые можно разморозить
    all_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            all_params.append((name, param))
    
    # Вычисляем количество размораживаемых слоев
    num_to_unfreeze = int(len(all_params) * unfreeze_ratio)
    
    # Размораживаем последние N слоев
    for name, param in all_params[-num_to_unfreeze:]:
        param.requires_grad = True
        print(f"Разморожен слой: {name}")
    
    # Проверяем, что хотя бы часть параметров разморожена
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Разморожено {trainable_params:,} из {total_params:,} параметров "
          f"({100. * trainable_params / total_params:.1f}%)")
    # Определяем устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Создаем модель
    num_classes = len(class_to_idx)
    model = create_model(model_name, num_classes).to(device)
    
    # Замораживаем все слои, кроме последнего
    model = set_parameter_requires_grad(model, False)
    model.fc = model.fc.to(device)  # Размораживаем последний слой
    
    # Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    # Планировщик скорости обучения
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    
    # История обучения
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    # Первая фаза: обучаем только голову
    print("\nPhase 1: Training only the classifier head")
    for epoch in range(cfg.freeze_epochs):
        print(f"\nEpoch {epoch+1}/{cfg.freeze_epochs}")
        
        # Обучаем одну эпоху
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Валидация
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device
        )
        
        # Обновляем историю
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Выводим метрики
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Обновляем скорость обучения
        scheduler.step()
    
    # Вторая фаза: размораживаем часть модели
    print("\nPhase 2: Fine-tuning the model")
    model = unfreeze_layers(model, cfg.unfreeze_ratio)
    
    # Обновляем оптимизатор для работы с размороженными параметрами
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr/10,  # Более низкая скорость обучения для тонкой настройки
        weight_decay=cfg.weight_decay
    )
    
    # Продолжаем обучение
    for epoch in range(cfg.freeze_epochs, cfg.epochs):
        print(f"\nEpoch {epoch+1}/{cfg.epochs}")
        
        # Обучаем одну эпоху
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Валидация
        val_loss, val_acc, all_preds, all_labels = validate(
            model, val_loader, criterion, device
        )
        
        # Обновляем историю
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Выводим метрики
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Обновляем скорость обучения
        scheduler.step()
    
    # Сохраняем модель
    model_path = cfg.output_dir / f"{model_name}.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_to_idx': class_to_idx,
        'history': history
    }, model_path)
    print(f"\nModel saved to {model_path}")
    
    return model, history, all_preds, all_labels
```

## 8. Запуск обучения моделей

```python
# Словарь для хранения результатов
results = {}

# Обучаем каждую модель
for model_name in cfg.models:
    model, history, preds, labels = train_model(model_name, cfg)
    results[model_name] = {
        'model': model,
        'history': history,
        'predictions': preds,
        'labels': labels
    }
    
    # Визуализация результатов
    plot_training_history(history, model_name, cfg)
    
    # Матрица ошибок
    class_names = list(class_to_idx.keys())
    plot_confusion_matrix(
        labels, preds, 
        class_names, model_name, cfg
    )
```

## 9. Сравнение моделей

```python
def plot_training_history(history, model_name, cfg):
    """Визуализирует кривые обучения и потерь."""
    os.makedirs(cfg.figures_dir, exist_ok=True)
    
    # График потерь
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Обучающая')
    plt.plot(history['val_loss'], label='Валидационная')
    plt.title(f'Функция потерь - {model_name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Потери')
    plt.legend()
    
    # График точности
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Обучающая')
    plt.plot(history['val_acc'], label='Валидационная')
    plt.title(f'Точность - {model_name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / f'training_curves_{model_name}.png')
    plt.show()

def plot_confusion_matrix(model, test_loader, class_names, cfg, model_name):
    """Строит и сохраняет матрицу ошибок."""
    device = next(model.parameters()).device
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Вычисляем матрицу ошибок
    cm = confusion_matrix(all_labels, all_preds)
    
    # Визуализация
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    
    plt.title(f'Матрица ошибок - {model_name}')
    plt.xlabel('Предсказанный класс')
    plt.ylabel('Истинный класс')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / f'confusion_matrix_{model_name}.png')
    plt.show()
    
    # Возвращаем метрики
    accuracy = accuracy_score(all_labels, all_preds)
    print(f'Точность на тестовом наборе: {accuracy:.4f}')
    
    return accuracy

def compare_models(results, cfg):
    """Сравнивает производительность всех моделей."""
    plt.figure(figsize=(15, 6))
    
    # Сравнение потерь
    plt.subplot(1, 2, 1)
    for model_name, history in results.items():
        plt.plot(history['train_loss'], '--', label=f'{model_name} (train)')
        plt.plot(history['val_loss'], '-', label=f'{model_name} (val)')
    
    plt.title('Сравнение потерь')
    plt.xlabel('Эпоха')
    plt.ylabel('Потери')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Сравнение точности
    plt.subplot(1, 2, 2)
    for model_name, history in results.items():
        plt.plot(history['train_acc'], '--', label=f'{model_name} (train)')
        plt.plot(history['val_acc'], '-', label=f'{model_name} (val)')
    
    plt.title('Сравнение точности')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / 'model_comparison.png')
    plt.show()
    
    # Вывод сводки по моделям
    print("\n" + "="*50)
    print("Сравнение моделей")
    print("="*50)
    
    for model_name, history in results.items():
        best_epoch = np.argmax(history['val_acc']) + 1
        print(f"\n{model_name}:")
        print(f"  Лучшая точность на валидации: {max(history['val_acc']):.2f}% (эпоха {best_epoch})")
        print(f"  Финальная точность на обучении: {history['train_acc'][-1]:.2f}%")
        print(f"  Финальная точность на валидации: {history['val_acc'][-1]:.2f}%")
    
    # Возвращаем результаты для последующего анализа
    return results
    for model_name, result in results.items():
        plt.plot(
            result['history']['val_loss'], 
            label=f'{model_name} (min: {min(result["history"]["val_loss"]):.4f})'
        )
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Сравнение точности
    plt.subplot(1, 2, 2)
    for model_name, result in results.items():
        plt.plot(
            result['history']['val_acc'],
            label=f'{model_name} (max: {max(result["history"]["val_acc"]):.2f}%)'
        )
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / 'model_comparison.png')
    plt.show()

# Сравниваем модели
compare_models(results, cfg)
```

## 10. Анализ результатов

### Выводы по обучению

1. **ConvNeXt Tiny**:
   - Быстрая сходимость благодаря CNN-архитектуре
   - Меньше требователен к вычислительным ресурсам
   - Хорошо работает с небольшими датасетами

2. **Vision Transformer (ViT)**:
   - Требует больше данных для сходимости
   - Может показать лучшие результаты при достаточном объеме данных
   - Более гибкая архитектура для различных задач

### Рекомендации
- Для небольших датасетов предпочтительнее использовать ConvNeXt
- При увеличении размера датасета стоит рассмотреть ViT
- Для улучшения результатов можно:
  - Увеличить количество эпох обучения
  - Поэкспериментировать с аугментациями
  - Попробовать другие архитектуры из timm
  - Использовать ансамблирование моделей

## 11. Сохранение лучшей модели

```python
def save_best_model(results, cfg):
    # Находим модель с наилучшей точностью на валидации
    best_model_name = max(
        results.items(),
        key=lambda x: max(x[1]['history']['val_acc'])
    )[0]
    
    best_model = results[best_model_name]['model']
    best_acc = max(results[best_model_name]['history']['val_acc'])
    
    # Сохраняем модель в формате ONNX
    dummy_input = torch.randn(1, 3, cfg.img_size, cfg.img_size).to(next(best_model.parameters()).device)
    onnx_path = cfg.output_dir / 'best_model.onnx'
    
    torch.onnx.export(
        best_model,
        dummy_input,
        onnx_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"\nBest model: {best_model_name} (Val Acc: {best_acc:.2f}%)")
    print(f"Model saved to {onnx_path}")

# Сохраняем лучшую модель
save_best_model(results, cfg)
```

## Заключение

В этом ноутбуке мы:
1. Подготовили и аугментировали данные
2. Реализовали стратегию замораживания/размораживания слоев
3. Обучили и сравнили две модели
4. Проанализировали результаты
5. Сохранили лучшую модель

Для дальнейшего улучшения можно рассмотреть:
- Использование большего количества данных
- Применение transfer learning с другими предобученными моделями
- Более тщательный подбор гиперпараметров
- Использование ансамблей моделей
