import os

# Lấy đường dẫn tuyệt đối của thư mục chứa code
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Tên thư mục xuất file
OUTPUT_FOLDER = "After_Adjustment"

# Đường dẫn hoàn chỉnh đến thư mục xuất file
OUTPUT_PATH = os.path.join(BASE_DIR, OUTPUT_FOLDER)

# Tự động tạo thư mục nếu chưa tồn tại
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Các thông số Audio mặc định
DEFAULT_SAMPLE_RATE = 44100