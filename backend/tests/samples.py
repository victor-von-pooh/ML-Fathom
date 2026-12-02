"""
テストが土台にする ML-Quest の見本の名前

見本の名前は ML-Quest が決めるので, 名前を写さず, 問題の設定の答えで選ぶ
(ML-Quest の find_example). 見本の名前を変えても, 取り込みのたびにテストが
落ちないため
"""
from ml_quest import PART, find_example

# 一から学習する列の予測で, 表の分類 (顧客の解約を当てる見本) と,
# 時系列の予測 (品ごとの売れる数の見本)
COLUMN = {f"{PART}.target.kind": "column"}
CLASSIFICATION_SAMPLE = find_example(
    "scratch", "predict", "classification", COLUMN
)
FORECAST_SAMPLE = find_example("scratch", "predict", "forecasting", COLUMN)
