import subprocess
import torch
from PIL import Image
import numpy as np
from torchvision.transforms.v2 import ToPILImage
import tempfile
from pathlib import Path
import io
import platform

def pil2tensor(images: Image.Image | list[Image.Image]) -> torch.Tensor:
    """Converts a PIL Image or a list of PIL Images to a tensor."""

    def single_pil2tensor(image: Image.Image) -> torch.Tensor:
        np_image = np.array(image).astype(np.float32) / 255.0
        if np_image.ndim == 2:  # Grayscale
            return torch.from_numpy(np_image).unsqueeze(0)  # (1, H, W)
        else:  # RGB or RGBA
            return torch.from_numpy(np_image).unsqueeze(0)  # (1, H, W, C)

    if isinstance(images, Image.Image):
        return single_pil2tensor(images)
    else:
        return torch.cat([single_pil2tensor(img) for img in images], dim=0)

class Upscayl_Upscaler:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "resolution": ("INT", {
                    "default": 2048,
                    "min": 1024,
                    "max": 4096,
                    "step": 64,
                    "display": "number",
                }),
                "model": (["upscayl-lite-4x",
                           "upscayl-standard-4x",
                           "ultrasharp-4x",
                           "ultramix-balanced-4x",
                           "remacri-4x",
                           "digital-art-4x",
                           "high-fidelity-4x"],
                          ),
                "upscayl_path": ("STRING", {
                    "default": "/opt/Upscayl/resources/bin/upscayl-bin",
                }),
                "models_path": ("STRING", {
                    "default": "/opt/Upscayl/resources/models",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("out_image",)
    FUNCTION = "upscayl_upscale"
    CATEGORY = "upscale tools"

    def upscayl_upscale(self, image, resolution, model, upscayl_path, models_path):
        
        upscayl_path = upscayl_path

        with torch.no_grad():
            pil_image = ToPILImage()(image.permute([0, 3, 1, 2])[0]).convert("RGB")

        input_path = tempfile.NamedTemporaryFile(suffix=".png").name
        output_path = tempfile.NamedTemporaryFile(suffix=".png").name
        
        pil_image.save(input_path)

        cmd = [
            upscayl_path,
            "-i", input_path,
            "-o", output_path,
            "-m", models_path,
            "-n", model,
            "-w", str(resolution),
            "-f", "png"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print("图片处理成功")
            else:
                print("错误:", result.stderr)
        except Exception as e:
            print("执行出错:", str(e))
        with open(output_path, 'rb') as f:
            file_bytes = f.read()
            output = Image.open(io.BytesIO(file_bytes))
            out_image = pil2tensor(output)
        Path(input_path).unlink()
        Path(output_path).unlink()
        return (out_image,)

class Upscayl_Upscaler_win:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "resolution": ("INT", {
                    "default": 2048,
                    "min": 1024,
                    "max": 4096,
                    "step": 64,
                    "display": "number",
                }),
                "model": (["upscayl-lite-4x",
                           "upscayl-standard-4x",
                           "ultrasharp-4x",
                           "ultramix-balanced-4x",
                           "remacri-4x",
                           "digital-art-4x",
                           "high-fidelity-4x"],
                          ),
                "upscayl_path": ("STRING", {
                    "default": r"C:\Program Files\upscayl-2.15.0-win\resources\bin\upscayl-bin.exe",
                }),
                "models_path": ("STRING", {
                    "default": r"C:\Program Files\upscayl-2.15.0-win\resources\models",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("out_image",)
    FUNCTION = "upscayl_upscale"
    CATEGORY = "upscale tools"

    def upscayl_upscale(self, image, resolution, model, upscayl_path, models_path):
        
        with torch.no_grad():
            pil_image = ToPILImage()(image.permute([0, 3, 1, 2])[0]).convert("RGB")

        # ✅ Windows 下使用 NamedTemporaryFile 时需要注意 delete=False
        input_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        output_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        input_path = input_file.name
        output_path = output_file.name
        input_file.close()
        output_file.close()
        
        pil_image.save(input_path)

        # ✅ Windows 下路径处理：使用原始字符串或转换路径分隔符
        cmd = [
            upscayl_path,  # 已经是完整路径，包含 .exe
            "-i", input_path,
            "-o", output_path,
            "-m", models_path,
            "-n", model,
            "-w", str(resolution),
            "-f", "png"
        ]
        
        print(f"执行命令: {' '.join(cmd)}")  # ✅ 调试：打印完整命令
        
        try:
            # ✅ Windows 下建议添加 shell=False（默认值，但明确指定更好）
            # ✅ 添加 creationflags 避免弹出命令行窗口
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
                shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            
            if result.returncode == 0:
                print("图片处理成功")
            else:
                print(f"错误 (返回码 {result.returncode}):")
                print(f"标准输出: {result.stdout}")
                print(f"标准错误: {result.stderr}")
        except Exception as e:
            print(f"执行出错: {str(e)}")
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise
        
        # 检查输出文件是否存在
        if not Path(output_path).exists():
            print(f" 输出文件不存在: {output_path}")
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise FileNotFoundError(f"Upscayl 未生成输出文件: {output_path}")
        
        # 读取输出图片
        with open(output_path, 'rb') as f:
            file_bytes = f.read()
            output = Image.open(io.BytesIO(file_bytes))
            out_image = pil2tensor(output)
        
        # 清理临时文件
        Path(input_path).unlink(missing_ok=True)
        Path(output_path).unlink(missing_ok=True)
        
        return (out_image,)
    

class Upscayl_Upscaler_Auto:
    """
    自动检测操作系统版本
    - Windows: 使用 .exe 和 Windows 路径
    - Linux/Mac: 使用 Unix 路径
    """

    def __init__(self):
        self.is_windows = platform.system() == "Windows"
        self.is_linux = platform.system() == "Linux"
        self.is_mac = platform.system() == "Darwin"

    @classmethod
    def INPUT_TYPES(s):
        # 根据操作系统自动设置默认路径
        is_windows = platform.system() == "Windows"
        
        if is_windows:
            default_upscayl = r"C:\Program Files\upscayl-2.15.0-win\resources\bin\upscayl-bin.exe"
            default_models = r"C:\Program Files\upscayl-2.15.0-win\resources\models"
        else:
            default_upscayl = "/opt/Upscayl/resources/bin/upscayl-bin"
            default_models = "/opt/Upscayl/resources/models"
        
        return {
            "required": {
                "image": ("IMAGE",),
                "resolution": ("INT", {
                    "default": 2048,
                    "min": 1024,
                    "max": 4096,
                    "step": 64,
                    "display": "number",
                }),
                "model": (["upscayl-lite-4x",
                           "upscayl-standard-4x",
                           "ultrasharp-4x",
                           "ultramix-balanced-4x",
                           "remacri-4x",
                           "digital-art-4x",
                           "high-fidelity-4x"],
                          ),
                "upscayl_path": ("STRING", {
                    "default": default_upscayl,
                }),
                "models_path": ("STRING", {
                    "default": default_models,
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("out_image",)
    FUNCTION = "upscayl_upscale"
    CATEGORY = "upscale tools"

    def upscayl_upscale(self, image, resolution, model, upscayl_path, models_path):
        """
        自动适配 Windows 和 Linux/Mac 的处理逻辑
        """
        
        with torch.no_grad():
            pil_image = ToPILImage()(image.permute([0, 3, 1, 2])[0]).convert("RGB")

        # Windows 和 Linux 使用不同的临时文件处理方式
        if self.is_windows:
            # Windows: delete=False 避免文件锁定
            input_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            output_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            input_path = input_file.name
            output_path = output_file.name
            input_file.close()
            output_file.close()
        else:
            # Linux/Mac: 直接使用文件名
            input_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
            output_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        
        pil_image.save(input_path)

        # 构建命令（跨平台通用）
        cmd = [
            upscayl_path,
            "-i", input_path,
            "-o", output_path,
            "-m", models_path,
            "-n", model,
            "-w", str(resolution),
            "-f", "png"
        ]
        
        try:
            # Windows 专用参数
            if self.is_windows:
                result = subprocess.run(
                    cmd, 
                    capture_output=True, 
                    text=True,
                    shell=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
                )
            else:
                # Linux/Mac: 标准调用
                result = subprocess.run(
                    cmd, 
                    capture_output=True, 
                    text=True,
                    shell=False
                )
            
            if result.returncode == 0:
                print("✅ 图片处理成功")
            else:
                print(f"错误 (返回码 {result.returncode}):")
                print(f"标准输出: {result.stdout}")
                print(f"标准错误: {result.stderr}")
                
        except Exception as e:
            print(f"执行出错: {str(e)}")
            # 清理临时文件
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise
        
        # ✅ 检查输出文件
        if not Path(output_path).exists():
            print(f"输出文件不存在: {output_path}")
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise FileNotFoundError(f"Upscayl 未生成输出文件: {output_path}")
        
        # 读取输出图片
        with open(output_path, 'rb') as f:
            file_bytes = f.read()
            output = Image.open(io.BytesIO(file_bytes))
            out_image = pil2tensor(output)
        
        # ✅ 清理临时文件
        Path(input_path).unlink(missing_ok=True)
        Path(output_path).unlink(missing_ok=True)
        
        return (out_image,)
