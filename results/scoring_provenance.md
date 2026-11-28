# 评分来源与口径

`human_correct` 为单人评分。初评由 Claude 辅助产生，经组内成员确认采纳；未做双人独立复核。

评分口径：关键事实完整且正确记 1，其余记 0；可回答题的拒答记 0。

无答案题的 `human_correct` 留空。`refusal_judgment` 只写入 `notes` 前缀，`refusal_correct` 保持评测脚本原值。
