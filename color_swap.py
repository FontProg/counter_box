import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def display_image_in_color_spaces(image_path):
    # Проверяем существование файла
    path = Path(image_path)
    if not path.exists():
        print(f"Ошибка: файл {image_path} не найден")
        return
    
    # Загружаем изображение
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        return
    
    # Конвертируем изображение в разные цветовые пространства
    # Исходное изображение (BGR - формат OpenCV по умолчанию)
    bgr = original_image
    
    # RGB
    rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    # HSV (Hue, Saturation, Value)
    hsv = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
    
    # LAB (Lightness, A, B)
    lab = cv2.cvtColor(original_image, cv2.COLOR_BGR2LAB)
    
    # YCrCb (Luma, Chroma red, Chroma blue)
    ycrcb = cv2.cvtColor(original_image, cv2.COLOR_BGR2YCrCb)
    
    # HLS (Hue, Lightness, Saturation)
    hls = cv2.cvtColor(original_image, cv2.COLOR_BGR2HLS)
    
    # Grayscale
    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Создаем subplot для отображения всех изображений
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Изображение в различных цветовых пространствах', fontsize=16)
    
    # Отображаем изображения
    images = [
        (bgr, 'BGR (Original)'),
        (rgb, 'RGB'),
        (hsv, 'HSV'),
        (lab, 'LAB'),
        (ycrcb, 'YCrCb'),
        (hls, 'HLS'),
        (gray, 'Grayscale')
    ]
    
    for i, (img, title) in enumerate(images):
        row = i // 4
        col = i % 4
        
        if len(img.shape) == 3:  # Цветное изображение
            if title == 'BGR (Original)':
                display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                display_img = img
            axes[row, col].imshow(display_img)
        else:  # Черно-белое изображение
            axes[row, col].imshow(img, cmap='gray')
        
        axes[row, col].set_title(title)
        axes[row, col].axis('off')
    
    # Убираем пустой subplot
    if len(images) < 8:
        axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Дополнительно: покажем гистограммы для каналов RGB
    show_rgb_histograms(rgb)

def show_rgb_histograms(rgb_image):
    """Показывает гистограммы для каждого канала RGB"""
    colors = ('r', 'g', 'b')
    channel_names = ('Red', 'Green', 'Blue')
    
    plt.figure(figsize=(12, 4))
    
    for i, color in enumerate(colors):
        histogram = cv2.calcHist([rgb_image], [i], None, [256], [0, 256])
        plt.plot(histogram, color=color, label=channel_names[i])
    
    plt.title('Гистограммы каналов RGB')
    plt.xlabel('Уровень интенсивности')
    plt.ylabel('Количество пикселей')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def show_individual_channels(image_path):
    """Показывает отдельные каналы для основных цветовых пространств"""
    original_image = cv2.imread(image_path)
    rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(original_image, cv2.COLOR_BGR2LAB)
    
    # Создаем фигуру для каналов
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # RGB каналы
    for i, (channel, name) in enumerate(zip(cv2.split(rgb), ['Red', 'Green', 'Blue'])):
        axes[0, i].imshow(channel, cmap='gray')
        axes[0, i].set_title(f'RGB - {name} channel')
        axes[0, i].axis('off')
    
    # HSV каналы
    hsv_channels = cv2.split(hsv)
    hsv_names = ['Hue', 'Saturation', 'Value']
    for i, (channel, name) in enumerate(zip(hsv_channels, hsv_names)):
        axes[1, i].imshow(channel, cmap='gray')
        axes[1, i].set_title(f'HSV - {name} channel')
        axes[1, i].axis('off')
    
    # LAB каналы
    lab_channels = cv2.split(lab)
    lab_names = ['Lightness', 'A', 'B']
    for i, (channel, name) in enumerate(zip(lab_channels, lab_names)):
        axes[2, i].imshow(channel, cmap='gray')
        axes[2, i].set_title(f'LAB - {name} channel')
        axes[2, i].axis('off')
    
    # Оригинальное изображение для сравнения
    axes[0, 3].imshow(rgb)
    axes[0, 3].set_title('Original RGB')
    axes[0, 3].axis('off')
    
    axes[1, 3].imshow(hsv)
    axes[1, 3].set_title('HSV')
    axes[1, 3].axis('off')
    
    axes[2, 3].imshow(lab)
    axes[2, 3].set_title('LAB')
    axes[2, 3].axis('off')
    
    plt.tight_layout()
    plt.show()

# Основной код
if __name__ == "__main__":
    image_path = r"box_counter_project\box_counter\images\pallet_12_5_4\right.png"
    
    print(f"Загружаем изображение: {image_path}")
    print("=" * 60)
    
    # Отображаем изображение в разных цветовых пространствах
    display_image_in_color_spaces(image_path)
    
    # Показываем отдельные каналы
    print("Отдельные каналы цветовых пространств:")
    show_individual_channels(image_path)
    
    # Дополнительная информация об изображении
    image = cv2.imread(image_path)
    if image is not None:
        print(f"\nИнформация об изображении:")
        print(f"Размер: {image.shape[1]} x {image.shape[0]} пикселей")
        print(f"Количество каналов: {image.shape[2] if len(image.shape) == 3 else 1}")
        print(f"Тип данных: {image.dtype}")