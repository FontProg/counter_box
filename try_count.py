import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json
from scipy.spatial.transform import Rotation as R

class Object3DDetector:
    def __init__(self):
        self.objects_3d = {}
        self.feature_detector = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher()
        
    def create_3d_model_from_views(self, object_name, views_dir):
        """
        Создает 3D модель объекта из трех видов
        """
        views_path = Path(views_dir) / object_name
        views = {}
        
        # Загружаем три вида
        for view_file in views_path.glob("*.jpg"):
            view_name = view_file.stem  # long, short, top
            img = cv2.imread(str(view_file))
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                views[view_name] = gray
                print(f"Загружен вид: {view_name} для {object_name}")
        
        if len(views) != 3:
            print(f"Предупреждение: для {object_name} найдено {len(views)} видов вместо 3")
        
        # Создаем простую 3D модель (bounding box + текстуры)
        model_3d = self._reconstruct_3d_model(views, object_name)
        self.objects_3d[object_name] = model_3d
        return model_3d
    
    def _reconstruct_3d_model(self, views, object_name):
        """
        Реконструирует простую 3D модель из трех видов
        """
        # Определяем предполагаемые размеры объекта на основе видов
        dimensions = self._estimate_dimensions(views)
        
        # Создаем 3D bounding box
        model_3d = {
            'name': object_name,
            'dimensions': dimensions,
            'keypoints': {},
            'descriptors': {},
            'views': views,
            '3d_points': self._create_3d_points(dimensions)
        }
        
        # Извлекаем особенности для каждого вида
        for view_name, view_img in views.items():
            kp, desc = self.feature_detector.detectAndCompute(view_img, None)
            model_3d['keypoints'][view_name] = kp
            model_3d['descriptors'][view_name] = desc
        
        return model_3d
    
    def _estimate_dimensions(self, views):
        """
        Оценивает размеры объекта на основе видов
        """
        # Простая эвристика: самый большой размер - длина, средний - ширина, маленький - высота
        sizes = []
        for view_name, img in views.items():
            h, w = img.shape
            sizes.append(max(h, w))
        
        sizes.sort(reverse=True)
        return {
            'length': sizes[0] if len(sizes) > 0 else 100,
            'width': sizes[1] if len(sizes) > 1 else 80,
            'height': sizes[2] if len(sizes) > 2 else 60
        }
    
    def _create_3d_points(self, dimensions):
        """
        Создает 3D точки для bounding box
        """
        l, w, h = dimensions['length'], dimensions['width'], dimensions['height']
        
        # 8 углов bounding box
        points_3d = np.array([
            [0, 0, 0],      # 0
            [l, 0, 0],      # 1  
            [l, w, 0],      # 2
            [0, w, 0],      # 3
            [0, 0, h],      # 4
            [l, 0, h],      # 5
            [l, w, h],      # 6
            [0, w, h]       # 7
        ], dtype=np.float32)
        
        return points_3d
    
    def detect_objects_on_pallet(self, pallet_image_path, threshold=0.6):
        """
        Обнаруживает объекты на изображении паллеты
        """
        image = cv2.imread(pallet_image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {pallet_image_path}")
        
        gray_pallet = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        results = {}
        
        for obj_name, model_3d in self.objects_3d.items():
            print(f"Поиск объекта: {obj_name}")
            detections = self._detect_single_object(gray_pallet, model_3d, threshold)
            results[obj_name] = {
                'count': len(detections),
                'detections': detections
            }
            print(f"Найдено: {len(detections)} экземпляров")
        
        return results
    
    def _detect_single_object(self, scene_img, model_3d, threshold):
        """
        Обнаруживает один тип объекта на сцене
        """
        detections = []
        
        # Пробуем сопоставить с каждым видом модели
        for view_name, view_img in model_3d['views'].items():
            view_desc = model_3d['descriptors'][view_name]
            
            if view_desc is None:
                continue
                
            # Находим особенности на сцене
            kp_scene, desc_scene = self.feature_detector.detectAndCompute(scene_img, None)
            
            if desc_scene is None:
                continue
            
            # Сопоставляем особенности
            matches = self.matcher.knnMatch(view_desc, desc_scene, k=2)
            
            # Фильтруем хорошие matches
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
            
            if len(good_matches) > 10:  # достаточно хороших matches
                # Пытаемся найти гомографию
                src_pts = np.float32([model_3d['keypoints'][view_name][m.queryIdx].pt 
                                    for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_scene[m.trainIdx].pt 
                                    for m in good_matches]).reshape(-1, 1, 2)
                
                try:
                    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    
                    if M is not None:
                        # Оцениваем качество совпадения
                        match_quality = np.sum(mask) / len(mask)
                        
                        if match_quality > threshold:
                            detection = {
                                'view': view_name,
                                'homography': M,
                                'quality': match_quality,
                                'matches_count': len(good_matches),
                                'position': self._estimate_position(M, model_3d['dimensions'])
                            }
                            detections.append(detection)
                except Exception as e:
                    print(f"Ошибка при поиске гомографии: {e}")
        
        # Фильтруем дубликаты
        return self._filter_duplicate_detections(detections)
    
    def _estimate_position(self, homography, dimensions):
        """
        Оценивает позицию объекта на основе гомографии
        """
        # Простая оценка позиции центра объекта
        h, w = dimensions['length'], dimensions['width']
        center_2d = np.dot(homography, np.array([[w/2], [h/2], [1]]))
        center_2d = center_2d / center_2d[2]
        
        return (int(center_2d[0][0]), int(center_2d[1][0]))
    
    def _filter_duplicate_detections(self, detections, distance_threshold=50):
        """
        Фильтрует близко расположенные дубликаты
        """
        filtered = []
        
        for det in detections:
            is_duplicate = False
            for existing in filtered:
                dist = np.linalg.norm(
                    np.array(det['position']) - np.array(existing['position'])
                )
                if dist < distance_threshold:
                    is_duplicate = True
                    # Оставляем detection с лучшим качеством
                    if det['quality'] > existing['quality']:
                        filtered.remove(existing)
                        filtered.append(det)
                    break
            
            if not is_duplicate:
                filtered.append(det)
        
        return filtered
    
    def visualize_3d_model(self, object_name):
        """
        Визуализирует 3D модель объекта
        """
        if object_name not in self.objects_3d:
            print(f"Модель {object_name} не найдена")
            return
        
        model = self.objects_3d[object_name]
        points = model['3d_points']
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Рисуем bounding box
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # низ
            [4, 5], [5, 6], [6, 7], [7, 4],  # верх
            [0, 4], [1, 5], [2, 6], [3, 7]   # боковые
        ]
        
        for edge in edges:
            ax.plot3D(*zip(points[edge[0]], points[edge[1]]), 'blue')
        
        ax.scatter3D(points[:, 0], points[:, 1], points[:, 2], s=50, c='red')
        ax.set_xlabel('Длина')
        ax.set_ylabel('Ширина')
        ax.set_zlabel('Высота')
        ax.set_title(f'3D модель: {object_name}\n'
                    f"Размеры: {model['dimensions']}")
        
        plt.show()
        
        # Показываем исходные виды
        fig, axes = plt.subplots(1, len(model['views']), figsize=(15, 5))
        for idx, (view_name, view_img) in enumerate(model['views'].items()):
            axes[idx].imshow(view_img, cmap='gray')
            axes[idx].set_title(f'Вид: {view_name}')
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def visualize_detections(self, pallet_image_path, results, output_path=None):
        """
        Визуализирует обнаруженные объекты
        """
        image = cv2.imread(pallet_image_path)
        image_with_detections = image.copy()
        
        colors = {
            'group_box': (0, 255, 0),
            'laptop': (255, 0, 0),
            'tablet': (0, 0, 255),
            'pallet': (255, 255, 0)
        }
        
        for obj_name, result in results.items():
            color = colors.get(obj_name, (128, 128, 128))
            
            for detection in result['detections']:
                center = detection['position']
                
                # Рисуем маркер
                cv2.circle(image_with_detections, center, 20, color, 2)
                cv2.putText(image_with_detections, 
                           f"{obj_name} ({detection['view']})", 
                           (center[0] - 30, center[1] - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                # Информация о качестве
                info = f"q:{detection['quality']:.2f}"
                cv2.putText(image_with_detections, info,
                           (center[0] - 15, center[1] + 35),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        if output_path:
            cv2.imwrite(output_path, image_with_detections)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(image_with_detections, cv2.COLOR_BGR2RGB))
        plt.title(f"Обнаруженные объекты: {Path(pallet_image_path).name}")
        plt.axis('off')
        plt.show()

def main():
    # Инициализация детектора
    detector = Object3DDetector()
    
    # Пути к данным
    objects_dir = "box_counter_project/objects"
    images_dir = "box_counter_project/images"
    
    # Создаем 3D модели для всех объектов
    object_names = ["group_box", "laptop", "tablet", "pallet"]
    
    print("СОЗДАНИЕ 3D МОДЕЛЕЙ:")
    print("=" * 50)
    
    for obj_name in object_names:
        try:
            detector.create_3d_model_from_views(obj_name, objects_dir)
            print(f"✓ Создана 3D модель для: {obj_name}")
            
            # Визуализируем модель
            detector.visualize_3d_model(obj_name)
            
        except Exception as e:
            print(f"✗ Ошибка создания модели для {obj_name}: {e}")
    
    # Анализ изображений паллет
    print("\nАНАЛИЗ ПАЛЛЕТ:")
    print("=" * 50)
    
    # Находим все папки с паллетами
    images_path = Path(images_dir)
    pallet_folders = [f for f in images_path.iterdir() if f.is_dir() and f.name.startswith('pallet_')]
    
    results_summary = {}
    
    for pallet_folder in pallet_folders:
        print(f"\nАнализ паллеты: {pallet_folder.name}")
        
        # Проверяем оба изображения (left.png и right.png)
        pallet_results = {}
        
        for side in ['left.png', 'right.png']:
            image_path = pallet_folder / side
            if image_path.exists():
                print(f"  Анализ: {side}")
                try:
                    results = detector.detect_objects_on_pallet(str(image_path))
                    pallet_results[side] = results
                    
                    # Суммируем количество
                    total_objects = sum(r['count'] for r in results.values())
                    print(f"    Найдено объектов: {total_objects}")
                    
                except Exception as e:
                    print(f"    Ошибка: {e}")
            else:
                print(f"  Изображение не найдено: {image_path}")
        
        results_summary[pallet_folder.name] = pallet_results
        
        # Визуализируем результаты для left.png
        left_image = pallet_folder / 'left.png'
        if left_image.exists() and 'left.png' in pallet_results:
            detector.visualize_detections(str(left_image), pallet_results['left.png'])
    
    # Финальная сводка
    print(f"\n{'='*60}")
    print("ФИНАЛЬНАЯ СВОДКА:")
    print(f"{'='*60}")
    
    for pallet_name, sides_results in results_summary.items():
        print(f"\n{pallet_name}:")
        for side, results in sides_results.items():
            total = sum(r['count'] for r in results.values())
            print(f"  {side}: {total} объектов")
            for obj_name, result in results.items():
                if result['count'] > 0:
                    print(f"    - {obj_name}: {result['count']}")

if __name__ == "__main__":
    main()