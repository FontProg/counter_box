import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_and_preprocess_image(image_path, use_clahe=True, clip_limit=3.0):
    """Загружает и предобрабатывает изображение с CLAHE"""
    path = Path(image_path)
    if not path.exists():
        print(f"Ошибка: файл {image_path} не найден")
        return None
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        return None
    
    # Применяем CLAHE если нужно
    if use_clahe:
        image = apply_clahe(image, clip_limit)
    
    # Уменьшаем шум
    image = cv2.GaussianBlur(image, (5, 5), 0)
    return image

def apply_clahe(image, clip_limit=3.0):
    """Применяет CLAHE к изображению"""
    # Создаем CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit)
    
    # Конвертируем в LAB пространство
    lab_img = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab_img)
    
    # Применяем CLAHE к L-каналу (светлоте)
    clahe_img = clahe.apply(l) 
    
    # Объединяем обратно
    update_lab_img = cv2.merge((clahe_img, a, b))  
    
    # Конвертируем обратно в BGR
    result = cv2.cvtColor(update_lab_img, cv2.COLOR_LAB2BGR)
    
    return result

def auto_canny_edge_detection(image, sigma=0.33):
    """Автоматический детектор границ Canny с подбором порогов"""
    # Конвертируем в grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Вычисляем медиану интенсивности пикселей
    v = np.median(gray)
    
    # Автоматически подбираем пороги на основе медианы
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    
    # Применяем детектор Canny
    edges = cv2.Canny(gray, lower, upper)
    
    return edges, (lower, upper), gray

def improve_edges_with_morphology(edges):
    """Улучшает границы с помощью морфологических операций"""
    # Закрытие (заполнение маленьких дырок)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close)
    
    # Открытие (удаление маленьких шумов)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    improved_edges = cv2.morphologyEx(closed_edges, cv2.MORPH_OPEN, kernel_open)
    
    return improved_edges

def find_and_filter_contours(edges, min_area=100, max_area=10000):
    """Находит и фильтрует контуры по площади"""
    # Находим все контуры
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Фильтруем контуры по площади
    filtered_contours = []
    contour_areas = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            filtered_contours.append(contour)
            contour_areas.append(area)
    
    return filtered_contours, contour_areas, hierarchy

def analyze_contours_properties(contours):
    """Анализирует свойства контуров"""
    properties = []
    
    for i, contour in enumerate(contours):
        # Площадь
        area = cv2.contourArea(contour)
        
        # Периметр
        perimeter = cv2.arcLength(contour, True)
        
        # Ограничивающий прямоугольник
        x, y, w, h = cv2.boundingRect(contour)
        
        # Отношение сторон
        aspect_ratio = w / h if h > 0 else 0
        
        # Коэффициент полноты (насколько контур заполняет прямоугольник)
        rect_area = w * h
        fullness = area / rect_area if rect_area > 0 else 0
        
        # Аппроксимация контура
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)
        
        properties.append({
            'index': i,
            'area': area,
            'perimeter': perimeter,
            'bounding_rect': (x, y, w, h),
            'aspect_ratio': aspect_ratio,
            'fullness': fullness,
            'vertices': vertices,
            'approx_contour': approx
        })
    
    return properties

def count_edges_statistics(edges, contours):
    """Подсчитывает статистику по границам и контурам"""
    # Статистика по пикселям границ
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.size
    edge_density = (edge_pixels / total_pixels) * 100
    
    # Статистика по контурам
    total_contour_area = sum(cv2.contourArea(cnt) for cnt in contours)
    avg_contour_area = total_contour_area / len(contours) if contours else 0
    
    return {
        'total_edge_pixels': edge_pixels,
        'edge_density_percent': edge_density,
        'contours_count': len(contours),
        'total_contour_area': total_contour_area,
        'avg_contour_area': avg_contour_area,
        'image_size': edges.shape
    }

def display_results(original_image, gray_image, edges, improved_edges, contours, properties, stats, thresholds):
    """Отображает результаты детектирования границ"""
    
    # Создаем изображение с отрисованными контурами
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    contours_image = original_rgb.copy()
    cv2.drawContours(contours_image, contours, -1, (0, 255, 0), 2)
    
    # Рисуем bounding boxes
    bbox_image = original_rgb.copy()
    for prop in properties:
        x, y, w, h = prop['bounding_rect']
        cv2.rectangle(bbox_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(bbox_image, str(prop['index']), (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # Создаем фигуру с результатами
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Анализ границ - Auto Canny (пороги: {thresholds})', fontsize=16)
    
    # Оригинальное изображение
    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title('Оригинальное изображение\n(с CLAHE и размытием)')
    axes[0, 0].axis('off')
    
    # Grayscale изображение
    axes[0, 1].imshow(gray_image, cmap='gray')
    axes[0, 1].set_title('Grayscale')
    axes[0, 1].axis('off')
    
    # Найденные границы (Canny)
    axes[0, 2].imshow(edges, cmap='gray')
    axes[0, 2].set_title(f'Auto Canny Edges\nПлотность: {stats["edge_density_percent"]:.1f}%')
    axes[0, 2].axis('off')
    
    # Улучшенные границы
    axes[1, 0].imshow(improved_edges, cmap='gray')
    axes[1, 0].set_title('Улучшенные границы\n(морфология)')
    axes[1, 0].axis('off')
    
    # Контуры на изображении
    axes[1, 1].imshow(contours_image)
    axes[1, 1].set_title(f'Найдено контуров: {stats["contours_count"]}')
    axes[1, 1].axis('off')
    
    # Bounding boxes
    axes[1, 2].imshow(bbox_image)
    axes[1, 2].set_title('Bounding Boxes\n(синие - прямоугольники, зеленые - контуры)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Дополнительная информация о контурах
    display_contours_info(properties, stats)

def display_contours_info(properties, stats):
    """Отображает подробную информацию о контурах"""
    print("\n" + "="*60)
    print("ДЕТАЛЬНАЯ ИНФОРМАЦИЯ О КОНТУРАХ")
    print("="*60)
    
    print(f"Всего контуров: {stats['contours_count']}")
    print(f"Общая площадь контуров: {stats['total_contour_area']:.0f} px²")
    print(f"Средняя площадь контура: {stats['avg_contour_area']:.0f} px²")
    print(f"Плотность границ: {stats['edge_density_percent']:.2f}%")
    print(f"Размер изображения: {stats['image_size'][1]} x {stats['image_size'][0]} px")
    
    if properties:
        print(f"\nИнформация по отдельным контурам:")
        print("-" * 80)
        print(f"{'№':<3} {'Площадь':<8} {'Периметр':<8} {'Размер':<12} {'Отн.стор':<8} {'Вершин':<6}")
        print("-" * 80)
        
        for prop in properties:
            x, y, w, h = prop['bounding_rect']
            print(f"{prop['index']:<3} {prop['area']:<8.0f} {prop['perimeter']:<8.1f} "
                  f"{w}x{h:<6} {prop['aspect_ratio']:<8.2f} {prop['vertices']:<6}")

def process_image_pipeline(image_path, min_area=100, max_area=10000, sigma=0.33):
    """Полный пайплайн обработки изображения"""
    print(f"Загружаем изображение: {image_path}")
    print("=" * 60)
    
    # 1. Загрузка и предобработка
    print("1. Загрузка и предобработка с CLAHE...")
    image = load_and_preprocess_image(image_path, use_clahe=True, clip_limit=3.0)
    if image is None:
        return None
    
    # 2. Детектирование границ
    print("2. Auto Canny детектирование границ...")
    edges, thresholds, gray_image = auto_canny_edge_detection(image, sigma)
    
    # 3. Улучшение границ
    print("3. Улучшение границ морфологическими операциями...")
    improved_edges = improve_edges_with_morphology(edges)
    
    # 4. Поиск и фильтрация контуров
    print("4. Поиск и фильтрация контуров...")
    contours, areas, hierarchy = find_and_filter_contours(improved_edges, min_area, max_area)
    
    # 5. Анализ свойств контуров
    print("5. Анализ свойств контуров...")
    properties = analyze_contours_properties(contours)
    
    # 6. Статистика
    print("6. Подсчет статистики...")
    stats = count_edges_statistics(improved_edges, contours)
    
    # 7. Отображение результатов
    print("7. Визуализация результатов...")
    display_results(image, gray_image, edges, improved_edges, contours, properties, stats, thresholds)
    
    return {
        'image': image,
        'edges': edges,
        'improved_edges': improved_edges,
        'contours': contours,
        'properties': properties,
        'stats': stats,
        'thresholds': thresholds
    }

# Основной код
if __name__ == "__main__":
    image_path = r"box_counter_project\box_counter\images\pallet_7_2_4\left.png"
    
    # Параметры обработки
    MIN_AREA = 100      # Минимальная площадь контура
    MAX_AREA = 10000    # Максимальная площадь контура  
    SIGMA = 0.33        # Параметр для Auto Canny (чем меньше - чувствительнее)
    
    print("🚀 ЗАПУСК АВТОМАТИЧЕСКОГО ДЕТЕКТОРА ГРАНИЦ")
    print("=" * 60)
    
    # Запускаем пайплайн обработки
    results = process_image_pipeline(image_path, MIN_AREA, MAX_AREA, SIGMA)
    
    if results is not None:
        print("\n🎯 ОБРАБОТКА ЗАВЕРШЕНА УСПЕШНО!")
        print("=" * 60)
        print(f"📊 ОСНОВНЫЕ РЕЗУЛЬТАТЫ:")
        print(f"   • Найдено контуров: {results['stats']['contours_count']}")
        print(f"   • Плотность границ: {results['stats']['edge_density_percent']:.2f}%")
        print(f"   • Пороги Canny: {results['thresholds']}")
        print(f"   • Параметр sigma: {SIGMA}")
        print(f"   • Фильтр площади: {MIN_AREA} - {MAX_AREA} px²")
    else:
        print("❌ Ошибка при обработке изображения!")