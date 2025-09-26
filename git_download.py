import os
import shutil
import subprocess
import sys
from pathlib import Path
import requests
import zipfile
import tempfile

def setup_project():
    """Основная функция настройки проекта"""
    
    # Параметры репозитория
    REPO_URL = "https://github.com/Yadro-Robotics/box_counter"
    REPO_NAME = "box_counter"
    PROJECT_DIR = Path("box_counter_project")  # Папка проекта на вашем компьютере
    
    print("🚀 Начинаем загрузку репозитория...")
    
    # Создаем папку проекта
    PROJECT_DIR.mkdir(exist_ok=True)
    os.chdir(PROJECT_DIR)
    
    print(f"📁 Рабочая директория: {Path.cwd()}")
    
    # Проверяем доступность Git
    if check_git_availability():
        # Способ 1: Через Git clone (предпочтительный)
        download_via_git(REPO_URL, REPO_NAME)
    else:
        # Способ 2: Через ZIP архив
        download_via_zip(REPO_URL, REPO_NAME)
    
    # Проверяем успешность загрузки
    if check_download_success(REPO_NAME):
        print("✅ Репозиторий успешно загружен!")
        analyze_repository_structure(REPO_NAME)
        create_project_structure()
    else:
        print("❌ Ошибка загрузки репозитория")

def check_git_availability():
    """Проверяет доступность Git"""
    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True)
        print("✅ Git доступен")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️ Git не доступен, будет использован ZIP архив")
        return False

def download_via_git(repo_url, repo_name):
    """Скачивает репозиторий через Git"""
    print(f"📥 Клонируем репозиторий через Git...")
    
    if os.path.exists(repo_name):
        print("🗑️ Удаляем существующую папку...")
        shutil.rmtree(repo_name)
    
    try:
        result = subprocess.run(
            ["git", "clone", repo_url],
            check=True,
            capture_output=True,
            text=True
        )
        print("✅ Git clone выполнен успешно")
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка Git: {e}")
        print(f"Stderr: {e.stderr}")
        raise

def download_via_zip(repo_url, repo_name):
    """Скачивает репозиторий через ZIP архив"""
    print(f"📥 Скачиваем ZIP архив...")
    
    # Формируем URL для ZIP архива
    zip_url = f"{repo_url}/archive/refs/heads/main.zip"
    
    try:
        # Создаем временную папку
        with tempfile.TemporaryDirectory() as temp_dir:
            zip_path = Path(temp_dir) / "repo.zip"
            
            # Скачиваем ZIP
            response = requests.get(zip_url, stream=True)
            response.raise_for_status()
            
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Разархивируем
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Находим распакованную папку
            extracted_folders = [f for f in Path(temp_dir).iterdir() if f.is_dir()]
            if extracted_folders:
                extracted_folder = extracted_folders[0]
                
                # Удаляем старую папку если существует
                if os.path.exists(repo_name):
                    shutil.rmtree(repo_name)
                
                # Переименовываем и перемещаем
                shutil.move(str(extracted_folder), repo_name)
                print("✅ ZIP архив успешно распакован")
            
    except Exception as e:
        print(f"❌ Ошибка загрузки ZIP: {e}")
        raise

def check_download_success(repo_name):
    """Проверяет успешность загрузки"""
    if not os.path.exists(repo_name):
        return False
    
    # Проверяем что папка не пустая
    items = list(Path(repo_name).iterdir())
    return len(items) > 0

def analyze_repository_structure(repo_name):
    """Анализирует структуру репозитория"""
    print("\n📊 Анализ структуры репозитория:")
    print("=" * 50)
    
    repo_path = Path(repo_name)
    
    # Функция для рекурсивного вывода структуры
    def print_tree(directory, prefix="", max_depth=3, current_depth=0):
        if current_depth > max_depth:
            return
            
        try:
            items = sorted(directory.iterdir())
            pointers = ["├──"] * (len(items) - 1) + ["└──"]
            
            for pointer, item in zip(pointers, items):
                if item.is_dir():
                    print(f"{prefix}{pointer} 📁 {item.name}/")
                    if current_depth < max_depth - 1:
                        extension = "│   " if pointer == "├──" else "    "
                        print_tree(item, prefix + extension, max_depth, current_depth + 1)
                else:
                    size = item.stat().st_size
                    size_str = f" ({size} bytes)" if size < 1024 else f" ({size//1024} KB)"
                    print(f"{prefix}{pointer} 📄 {item.name}{size_str}")
        except PermissionError:
            print(f"{prefix}❌ Нет доступа к {directory.name}")
    
    print_tree(repo_path)
    
    # Показываем содержимое ключевых файлов
    print("\n📋 Содержимое ключевых файлов:")
    print("=" * 50)
    
    key_files = [
        "README.md",
        "train_labels.csv",
        "requirements.txt",
        "docker-compose.yml",
        "Dockerfile"
    ]
    
    for file_name in key_files:
        file_path = repo_path / file_name
        if file_path.exists():
            print(f"\n=== {file_name} ===")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Показываем первые 500 символов
                    print(content[:500] + "..." if len(content) > 500 else content)
            except UnicodeDecodeError:
                print("⚠️ Файл содержит бинарные данные")
            except Exception as e:
                print(f"❌ Ошибка чтения: {e}")

def create_project_structure():
    """Создает дополнительную структуру проекта"""
    print("\n🏗️ Создаем структуру проекта...")
    
    # Создаем папки для нашего решения
    folders = [
        "src",
        "models",
        "data/raw",
        "data/processed",
        "results",
        "tests",
        "notebooks"
    ]
    
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
        print(f"✅ Создана папка: {folder}")
    
    # Создаем базовые файлы
    create_basic_files()

def create_basic_files():
    """Создает базовые файлы проекта"""
    
    # requirements.txt
    requirements_content = """torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
opencv-python>=4.7.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=9.5.0
requests>=2.28.0
matplotlib>=3.5.0
seaborn>=0.12.0
tqdm>=4.64.0
"""
    
    with open("requirements.txt", "w", encoding="utf-8") as f:
        f.write(requirements_content)
    print("✅ Создан requirements.txt")
    
    # .gitignore
    gitignore_content = """# Data
data/raw/
data/processed/
models/
results/
 
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
 
# Virtual environment
venv/
env/
 
# IDE
.vscode/
.idea/
*.swp
*.swo
"""
    
    with open(".gitignore", "w", encoding="utf-8") as f:
        f.write(gitignore_content)
    print("✅ Создан .gitignore")

def main():
    """Основная функция"""
    try:
        setup_project()
        print("\n🎉 Проект успешно настроен!")
        print("\n📋 Дальнейшие действия:")
        print("1. Установите зависимости: pip install -r requirements.txt")
        print("2. Изучите структуру репозитория в папке box_counter/")
        print("3. Начните разработку решения в папке src/")
        
    except Exception as e:
        print(f"\n💥 Критическая ошибка: {e}")
        print("Попробуйте запустить скрипт с правами администратора или проверьте подключение к интернету")

if __name__ == "__main__":
    main()