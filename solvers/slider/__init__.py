"""滑块验证码类型声明：类型元信息放包入口，保证先于任何方案模块注册。"""

from core.models import CaptchaType, ImageInputSpec
from core.registry import register_type

register_type(
    CaptchaType(
        id="slider",
        name="滑块验证码",
        description="返回缺口从左边界起的横坐标（像素），用于计算拖动距离。",
        inputs=(
            ImageInputSpec("image", True, "带缺口的底图（RGB/RGBA）"),
            ImageInputSpec("background", False, "完整背景图（有它时用列差分，更稳）"),
            ImageInputSpec("piece", False, "拼图块（RGBA PNG；仅滑块拼图 block 方案使用）"),
        ),
        output='{"x": 78}',
        how=(
            "有背景图时逐像素求差取列峰值；只有一张图时退化为竖直边缘搜索（先验更低）；"
            "拼图滑块用拼图块 alpha 轮廓对齐底图的暗缺口/高亮边线。"
        ),
    )
)
