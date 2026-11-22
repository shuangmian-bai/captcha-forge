"""算术求值：符号归一、优先级、错误边界。"""

import pytest

from core import expr


@pytest.mark.parametrize(
    "text,expected",
    [
        ("7+8=?", 15),
        ("9x3", 27),
        ("12÷3", 4),
        ("(2+3)*4", 20),
        ("8-3=?", 5),
        ("3-2", 1),
        ("6/3", 2),
    ],
)
def test_evaluate(text, expected):
    assert expr.evaluate(text) == expected


def test_normalize_strips_suffix_and_whitespace():
    assert expr.normalize(" 7 × 8 ＝ ？ ") == "7*8"


def test_zero_division_is_explicit():
    with pytest.raises(expr.ExprError):
        expr.evaluate("4/0")


def test_rejects_garbage():
    with pytest.raises(expr.ExprError):
        expr.evaluate("abc")


def test_too_long_expression():
    with pytest.raises(expr.ExprError):
        expr.evaluate("+".join(["1"] * 40))


def test_float_result_kept():
    assert expr.evaluate("7/2") == 3.5
