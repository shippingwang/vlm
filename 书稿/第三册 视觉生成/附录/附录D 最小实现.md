# 附录 D 最小实现

正文代码说明训练与采样的数据流，完整模型和检查点由具体实验提供。配套文件[基础采样.py](../代码/基础采样.py)提供可独立导入的张量算子，使用PyTorch即可在CPU上验证。

## 基础算子

| 函数 | 内容 | 正文 |
| --- | --- | --- |
| vp_from_v | 扩散v参数换算 | 第4章 |
| ddpm_step | 相邻步高斯更新 | 第4章 |
| ddim_step | 跨时间点更新 | 第4、7章 |
| euler_step、heun_step | ODE数值更新 | 第8、9章 |
| patchify、unpatchify | latent网格与序列互换 | 补充算子 |
| causal_mask | 因果注意力掩码 | 第14章 |
| masked_cross_entropy | 未知位置监督 | 第15章 |
| sample_with_probability | 类别抽样及所抽编号的概率 | 第14、15章 |

这些算子不下载模型，也不代替训练流程。DDPM与DDIM输入的noise schedule中的系数必须匹配，流速度与扩散v不能互换，代码中的noise由调用者提供以便控制随机性。

## 网格检查

将配套代码目录加入Python导入路径后，可以验证网格与序列互逆：

```python
import torch
from 基础采样 import patchify, unpatchify

z = torch.arange(2 * 3 * 8 * 12).reshape(2, 3, 8, 12)
tokens = patchify(z, ph=2, pw=3)
restored = unpatchify(tokens, channels=3, height=8, width=12, ph=2, pw=3)
assert torch.equal(z, restored)
```

## 积分检查

对 \(\dot x=x\)，初值 \(x(0)=1\)，解析解为 \(x(t)=e^t\)。固定终点、减半步长，Euler误差通常约减半，Heun误差通常约减少到四分之一。这验证第8章的阶数关系，图像质量仍需真实生成模型的独立评测。

## 系统组件

[生成系统.py](../代码/生成系统.py)对应第4—9章，另外提供noise schedule、批量加噪、预测转换、条件丢弃、CFG以及扩散和流的完整latent采样循环。模块接收调用方提供的模型与条件，不包含预训练权重。扩散数组包含索引0，流时间统一为数据0、噪声1。
