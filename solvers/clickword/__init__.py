"""点选文字（AJ-Captcha clickWord）类型声明。

类型元信息放包入口，保证先于任何方案模块注册（同 slider 类型）。
"""

from core.models import CaptchaType, ImageInputSpec
from core.registry import register_type

register_type(
    CaptchaType(
        id="clickword",
        name="点选文字",
        description="按给定文字顺序返回点击坐标（AJ-Captcha clickWord）。",
        inputs=(
            ImageInputSpec("image", True, "含待选文字的验证码底图（RGB）"),
        ),
        output='{"points": [[120, 76], [154, 43], [234, 39]]}',
        how=(
            "hints.wordList 给出文字顺序；对底图取高饱和掩膜→连通域候选框→"
            "多字体/多字号/多角度渲染字形做 NCC→互异分配候选框→按顺序返回框中心。"
        ),
    )
)
