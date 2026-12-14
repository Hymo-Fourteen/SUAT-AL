import os
import sys

from PIL import Image

# 用法一：直接改这里，然后运行 python img_size.py（不带参数时使用它）
# 支持单张图片，也支持用列表放多张
IMAGE_PATH = "test.jpg"
# IMAGE_PATH = ["a.jpg", "b.png"]

def print_size(path: str) -> None:
    # 展开 ~ 和相对路径，方便直接粘贴路径
    path = os.path.expanduser(path)
    path = os.path.abspath(path)

    if not os.path.isfile(path):
        print(f"{path}: 文件不存在")
        return

    try:
        with Image.open(path) as img:
            # 只读头部信息，不解码整张图，超大图也很快
            w, h = img.size
            print(f"{path}: {w} x {h}")
    except Exception as e:
        print(f"{path}: 读取失败 - {e}")

def main() -> None:
    if len(sys.argv) >= 2:
        # 用法二：命令行传路径，可传多个
        paths = sys.argv[1:]
    elif isinstance(IMAGE_PATH, str):
        paths = [IMAGE_PATH]
    else:
        paths = list(IMAGE_PATH)

    for p in paths:
        print_size(p)

if __name__ == "__main__":
    main()