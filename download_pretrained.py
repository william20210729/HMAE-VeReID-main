import os
import gdown
import torch

def download_pretrained():
    # 创建预训练模型目录
    os.makedirs('./pretrained', exist_ok=True)
    
    # Swin Transformer预训练模型
    url = 'https://drive.google.com/uc?id=1Qh5FyQJXJ8Z0Z0Z0Z0Z0Z0Z0Z0Z0Z0Z0'
    output = './pretrained/swin_base_patch4_window7_224.pth'
    
    if not os.path.exists(output):
        print("Downloading Swin Transformer pretrained weights...")
        gdown.download(url, output, quiet=False)
    else:
        print("Pretrained weights already exist.")

if __name__ == '__main__':
    download_pretrained() 