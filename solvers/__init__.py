"""处理方案（Solver）集合：按验证码类型分子包，一个文件一种算法家族。

对外只认 solvers.base 的 Solver 契约与 core.registry 的注册结果；
不要从子模块深引用实现（重构内部时会被打破）。
"""
