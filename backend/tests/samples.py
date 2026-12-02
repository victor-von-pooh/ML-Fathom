"""
テストが土台にする ML-Quest の見本の名前

見本の名前は ML-Quest が決めるので, 名前を写さず, 問題の設定の答え (一から学習する
列の予測のタスク) で選ぶ. 見本の名前を変えても, 取り込みのたびにテストが落ちないため
"""
import ml_quest


def sample_name(task: str) -> str:
    """
    一から学習する列の予測で, タスクが task の最初の見本の名前を返す関数

    Parameters
    ----------
    task: str
        タスク (classification, forecasting など)

    Returns
    ----------
    name: str
        見本の名前
    """
    value = ml_quest.active_value
    for name in ml_quest.EXAMPLES:
        problem = ml_quest.example_problem(name)
        if (value(problem, f"{ml_quest.PART}.method") == "scratch"
                and value(problem, f"{ml_quest.PART}.target.kind") == "column"
                and value(problem, f"{ml_quest.PART}.task") == task):
            return str(name)
    raise LookupError(f"タスク {task} の見本がありません")


# 表の分類 (顧客の解約を当てる見本) と, 時系列の予測 (品ごとの売れる数の見本)
CLASSIFICATION_SAMPLE = sample_name("classification")
FORECAST_SAMPLE = sample_name("forecasting")
