"""
SDXL 模型加载和推理封装
从挂载路径加载模型并提供图像生成功能
"""
import torch
from diffusers import StableDiffusionXLPipeline
from io import BytesIO
from PIL import Image
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 模型路径（白山智算挂载路径）
MODEL_DIR = "/models/sdxl_base"
MODEL_FILE = "sd_xl_base_1.0.safetensors"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

# 全局 pipeline 实例
_pipeline = None


def get_device():
    """检测并返回可用设备"""
    if torch.cuda.is_available():
        device = "cuda:0"
        logger.info(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA 版本: {torch.version.cuda}")
    else:
        device = "cpu"
        logger.warning("未检测到 CUDA，使用 CPU（速度会很慢）")
    return device


def load_model():
    """加载 SDXL 模型"""
    global _pipeline
    
    if _pipeline is not None:
        logger.info("模型已加载，跳过重复加载")
        return _pipeline
    
    device = get_device()
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"模型文件不存在: {MODEL_PATH}\n"
            f"请确认白山智算的云存储已正确挂载到 {MODEL_DIR}"
        )
    
    logger.info(f"开始加载模型: {MODEL_PATH}")
    
    try:
        # 使用 from_single_file 加载 safetensors 格式的模型
        _pipeline = StableDiffusionXLPipeline.from_single_file(
            MODEL_PATH,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            use_safetensors=True,
        )
        
        # 移动到指定设备
        _pipeline = _pipeline.to(device)
        
        # 启用内存优化（如果支持）
        if hasattr(_pipeline, "enable_model_cpu_offload"):
            _pipeline.enable_model_cpu_offload()
        elif hasattr(_pipeline, "enable_attention_slicing"):
            _pipeline.enable_attention_slicing()
        
        logger.info("模型加载完成")
        return _pipeline
        
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        raise


def generate_image(
    prompt: str,
    negative_prompt: str = "",
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    width: int = 1024,
    height: int = 1024,
    seed: int = None,
) -> bytes:
    """
    生成图像
    
    Args:
        prompt: 正向提示词
        negative_prompt: 负向提示词
        num_inference_steps: 推理步数（默认 50）
        guidance_scale: 引导强度（默认 7.5）
        width: 图像宽度（默认 1024）
        height: 图像高度（默认 1024）
        seed: 随机种子（None 表示随机）
    
    Returns:
        PNG 格式的图像字节流
    """
    global _pipeline
    
    # 确保模型已加载
    if _pipeline is None:
        _pipeline = load_model()
    
    # 设置随机种子
    generator = None
    if seed is not None:
        generator = torch.Generator(device=_pipeline.device).manual_seed(seed)
    
    logger.info(f"开始生成图像: prompt='{prompt[:50]}...', steps={num_inference_steps}, size={width}x{height}")
    
    try:
        # 生成图像
        image = _pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        ).images[0]
        
        # 转换为 PNG 字节流
        buf = BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        
        logger.info("图像生成完成")
        return buf.getvalue()
        
    except Exception as e:
        logger.error(f"图像生成失败: {str(e)}")
        raise


def warmup():
    """预热模型（可选，用于首次加载后测试）"""
    logger.info("开始模型预热...")
    try:
        generate_image(
            prompt="a cat",
            num_inference_steps=1,
            width=512,
            height=512,
        )
        logger.info("模型预热完成")
    except Exception as e:
        logger.warning(f"模型预热失败（可忽略）: {str(e)}")

