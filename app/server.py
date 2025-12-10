"""
FastAPI 服务：提供 SDXL 图像生成 API
监听 0.0.0.0:8188 端口
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
import logging
from pipeline import generate_image, load_model, warmup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SDXL 图像生成服务",
    description="基于 Stable Diffusion XL 的图像生成 API",
    version="1.0.0"
)


class GenRequest(BaseModel):
    """图像生成请求模型"""
    prompt: str = Field(..., description="正向提示词", min_length=1, max_length=1000)
    negative_prompt: Optional[str] = Field(default="", description="负向提示词", max_length=1000)
    num_inference_steps: Optional[int] = Field(default=50, description="推理步数", ge=1, le=100)
    guidance_scale: Optional[float] = Field(default=7.5, description="引导强度", ge=1.0, le=20.0)
    width: Optional[int] = Field(default=1024, description="图像宽度", ge=512, le=2048)
    height: Optional[int] = Field(default=1024, description="图像高度", ge=512, le=2048)
    seed: Optional[int] = Field(default=None, description="随机种子")


@app.on_event("startup")
async def startup_event():
    """服务启动时加载模型"""
    logger.info("服务启动中...")
    try:
        load_model()
        logger.info("模型加载成功，服务就绪")
        # 可选：预热模型（会消耗一些资源）
        # warmup()
    except Exception as e:
        logger.error(f"服务启动失败: {str(e)}")
        raise


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "service": "SDXL Image Generation",
        "model_loaded": True
    }


@app.post("/generate")
async def generate(req: GenRequest):
    """
    生成图像
    
    请求体示例:
    ```json
    {
        "prompt": "a beautiful landscape",
        "negative_prompt": "blurry, low quality",
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "width": 1024,
        "height": 1024,
        "seed": 42
    }
    ```
    
    返回: PNG 格式的图像字节流
    """
    try:
        logger.info(f"收到生成请求: prompt='{req.prompt[:50]}...'")
        
        # 调用 pipeline 生成图像
        image_bytes = generate_image(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt or "",
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            width=req.width,
            height=req.height,
            seed=req.seed,
        )
        
        logger.info(f"图像生成成功，大小: {len(image_bytes)} 字节")
        
        # 返回 PNG 图片
        return Response(
            content=image_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": "inline; filename=generated.png"
            }
        )
        
    except FileNotFoundError as e:
        logger.error(f"模型文件未找到: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"模型文件未找到，请检查挂载路径: {str(e)}"
        )
    except Exception as e:
        logger.error(f"生成失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"图像生成失败: {str(e)}"
        )


@app.get("/")
async def root():
    """根路径，返回 API 信息"""
    return {
        "service": "SDXL Image Generation API",
        "version": "1.0.0",
        "endpoints": {
            "POST /generate": "生成图像",
            "GET /health": "健康检查",
            "GET /docs": "API 文档（Swagger UI）"
        }
    }


if __name__ == "__main__":
    # 监听所有网络接口，端口 8188
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8188,
        log_level="info"
    )

