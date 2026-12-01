"""data_processing: chia train / validation / test theo đúng cách của từng bài toán.

- Propensity (mua / quay lại trong H ngày tới):    temporal_split, split_of, to_day_index
- Dự báo chuỗi thời gian (backtest nhiều mốc):     backtest_split, backtest_indices
- Hệ gợi ý (giữ tương tác cuối của từng người):    leave_last_out
- Chấm điểm tín dụng (theo vintage giải ngân):     vintage_split

Dùng nhanh:
    split = dp.temporal_split(start=200, end=711, horizon=7, val="14W", test="16W")
    features["split"] = dp.split_of(features["cutoff"], split)
"""

from .backtest import backtest_indices, backtest_split
from .recsys import leave_last_out
from .splits import SplitWarning, split_of, temporal_split, to_day_index
from .vintage import vintage_split

__all__ = [
    "temporal_split", "split_of", "to_day_index",
    "backtest_split", "backtest_indices",
    "leave_last_out",
    "vintage_split",
    "SplitWarning",
]
