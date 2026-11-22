"""算术表达式求值：只支持整数与 + - * / 和括号。

安全边界
    不用 eval / ast.literal_eval 之外的任何动态执行：这里手写递归下降，
    即使识别结果里混入奇怪字符也只会抛 ExprError，不会执行任意代码。
"""

from __future__ import annotations

import re
from typing import List, Tuple, Union

Number = Union[int, float]

_FULLWIDTH = str.maketrans({"×": "*", "x": "*", "X": "*", "÷": "/", "＝": "=", "？": "?", "（": "(", "）": ")", "－": "-", "＋": "+", "＊": "*", "／": "/"})
_TOKEN_RE = re.compile(r"\d+|[+\-*/()]")
_TRAILING = re.compile(r"[=?]+\s*$")

MAX_TOKENS = 32
MAX_ABS_RESULT = 1e12


class ExprError(ValueError):
    """表达式不合法或无法求值。"""


def normalize(text: str) -> str:
    """统一符号：全角/乘号变体/尾部等号问号。"""
    cleaned = (text or "").translate(_FULLWIDTH)
    cleaned = re.sub(r"\s+", "", cleaned)
    return _TRAILING.sub("", cleaned)


def tokenize(expr: str) -> List[str]:
    tokens: List[str] = []
    position = 0
    while position < len(expr):
        match = _TOKEN_RE.match(expr, position)
        if not match:
            raise ExprError(f"无法识别的字符：{expr[position]!r}")
        tokens.append(match.group(0))
        position = match.end()
    if not tokens:
        raise ExprError("表达式为空")
    if len(tokens) > MAX_TOKENS:
        raise ExprError("表达式过长")
    return tokens


class _Parser:
    def __init__(self, tokens: List[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.pos += 1
        return token

    def parse(self) -> Number:
        value = self.expression()
        if self.pos != len(self.tokens):
            raise ExprError(f"多余符号：{self.tokens[self.pos]}")
        return value

    def expression(self) -> Number:
        value = self.term()
        while self.peek() in {"+", "-"}:
            op = self.take()
            right = self.term()
            value = value + right if op == "+" else value - right
        return value

    def term(self) -> Number:
        value = self.factor()
        while self.peek() in {"*", "/"}:
            op = self.take()
            right = self.factor()
            if op == "*":
                value = value * right
            else:
                if abs(float(right)) < 1e-12:
                    raise ExprError("除数为 0")
                value = value / right
        return value

    def factor(self) -> Number:
        token = self.take()
        if token == "-":
            return -self.factor()
        if token == "(":
            value = self.expression()
            if self.take() != ")":
                raise ExprError("括号不匹配")
            return value
        if token.isdigit():
            return int(token)
        raise ExprError(f"意外的符号：{token!r}")


def evaluate(expr: str) -> Number:
    """求值；整数结果返回 int，带小数返回 float。"""
    normalized = normalize(expr)
    if not normalized:
        raise ExprError("表达式为空")
    value = _Parser(tokenize(normalized)).parse()
    if isinstance(value, float) and abs(value) < MAX_ABS_RESULT and float(value).is_integer():
        return int(value)
    if abs(float(value)) > MAX_ABS_RESULT:
        raise ExprError("结果超出合理范围")
    return value


def answer_of(text: str) -> Tuple[Number, str]:
    """从识别文本得到答案与规范化表达式，供 candidate.detail 展示。"""
    normalized = normalize(text)
    return evaluate(normalized), normalized
