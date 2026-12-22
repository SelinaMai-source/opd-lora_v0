# ACL Main · 实验结果

[已登记的 134 次实验](plan.json)沿用 [Stage 1 的 36 次筛选](../stage1/)，详见[实验协议](../../../docs/acl_main.md)。

## Step 1 · 校准与选值

已完成两档新增 λ 的 12 次运行。根据[训练监控集审核记录](calibration/)锁定[全篇 λ = 0.2](lambda_decision.json)。锁定后统一披露[三档终局指标](sensitivity.md)与[逐种子结果](sensitivity.json)。

## Step 2–5 · 已放行

| 组别 | 计划次数 | 条件 |
|---|---:|---|
| 基线 | 48 | 两个锚点和六个本地适配方法 |
| 五种子消融 | 20 | 新增 2024 与 2025 |
| 第二个模型 | 24 | Qwen2.5-7B-Instruct，原顺序 |
| 第二个顺序 | 24 | Llama 3.1 8B Instruct，顺序 B |
| 机制诊断 | 6 | 三种策略，种子 456 |
