from pathlib import Path
from typing import Any
from urllib.parse import quote

import ml_eda
import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_fathom import usage
from ml_fathom.api import all_decisive, decisive_used, feature_issues
from ml_fathom.app import create_app
from ml_fathom.store import SourceStore
from ml_fathom.usage import (
    chain_gap,
    decisive_columns,
    decisive_rule,
    is_sequence,
    number_text,
)

# テストで使うトークン
TOKEN = "test-token"

# 2 段目の名前
PART = "傘"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークンを送り, 2 段目を選んだクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={
        "x-fathom-token": TOKEN, "x-ml-part": quote(PART)
    })

    return client


def weather(rows: int = 300) -> pd.DataFrame:
    """
    日ごとの天気の表を作る関数 (umbrella は rain が 1 以上なら 1)

    Parameters
    ----------
    rows: int = 300
        日の数

    Returns
    ----------
    frame: pd.DataFrame
        date, temp_mean, humidity, pressure, rain, umbrella の表
    """
    # 雨の量は 0 の日が多く, 0.5 刻み
    generator = np.random.default_rng(0)
    rain = np.where(generator.random(rows) < 0.6, 0.0,
                    np.round(generator.exponential(4, rows) * 2) / 2)
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=rows).strftime(
            "%Y-%m-%d"
        ),
        "temp_mean": np.round(generator.normal(15, 5, rows), 1),
        "humidity": generator.integers(30, 95, rows),
        "pressure": np.round(generator.normal(1010, 5, rows), 1),
        "rain": rain,
        "umbrella": (rain >= 1).astype(int),
    })

    return frame


def part(
    name: str, target: str, task: str, known: list[str],
    unknown: list[str]
) -> dict[str, Any]:
    """
    段の答えを作る関数

    Parameters
    ----------
    name: str
        段の名前
    target: str
        目的変数
    task: str
        タスク
    known: list[str]
        予測の時点で分かる列
    unknown: list[str]
        予測の時点で分からない列

    Returns
    ----------
    entry: dict[str, Any]
        段の答え
    """
    # 1 段目は 3 日先の値, 2 段目はその日の分類
    entry: dict[str, Any] = {
        "id": name, "role": "predict", "method": "scratch",
        "target": {"source": "column", "kind": "column", "column": target},
        "task": task, "item": "日ごとの 1 行", "what": f"{target} の予測",
        "baseline": "前の日と同じと答える",
        "information": {"known": known, "unknown": unknown},
    }
    if task == "forecasting":
        entry.update({
            "unit": "window", "output": "value", "time_column": "date",
            "available_lag": 1, "horizon": 3, "horizon_mode": "point",
            "evaluation": {"metric": "mae"},
            "current": {"type": "lag", "periods": 4},
        })
    else:
        entry.update({
            "unit": "row", "output": "class", "positive": "1",
            "split_time_column": "date",
            "evaluation": {"metric": "accuracy"},
            "from": [{"part": "1 段目", "output": name, "column": name}
                     for name in ("temp_mean", "humidity", "pressure")],
        })

    return entry


def umbrella_problem(tmp_path: Path, known: list[str]) -> Path:
    """
    2 段の傘の問題を, 天気の表を入れて保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    known: list[str]
        2 段目の予測の時点で分かる列

    Returns
    ----------
    file: Path
        problem.yaml
    """
    # 2 段目の分からない列は, 分かる列でも目的変数でもない列
    data = tmp_path / "weather.csv"
    weather().to_csv(data, index=False)
    columns = ["date", "temp_mean", "humidity", "pressure", "rain"]
    problem: dict[str, Any] = {
        "format_version": 3, "name": "傘を持っていくか",
        "created_at": "2026-12-08T21:30:19+09:00",
        "issue": {
            "owner": "自分", "pain": "傘を持っていくかを決められない",
            "current": "前の日の天気予報を見て決める",
            "kpi": {"name": "濡れた日の数", "unit": "日 / 月",
                    "better": "lower"},
        },
        "decomposition": [{
            "cause": "3 日後の天気が分からない",
            "lever": "3 日後の天気を予測し、傘が要るかを決める", "ml": True,
        }],
        "action": {
            "what": "3 日後に傘を持っていくか", "who": "自分",
            "when": "その日の朝",
            "decision": {"type": "triage", "miss_cost": 5,
                         "false_alarm_cost": 1},
            "terms": {"action": "に傘を持っていく", "unit": "日"},
            "part": PART,
        },
        "verification": {
            "method": "backtest", "backtest": "テスト用と同じ期間",
            "success": "持っていかない場合より損が小さい",
        },
        "operation": {"review": "月に 1 回", "approver": "自分",
                      "stop": "損が大きければやめる"},
        "ml": {"use": True, "reason": "過去の観測から予測できそう", "parts": [
            part("1 段目", "temp_mean", "forecasting", ["date"],
                 [n for n in columns if n not in ("date", "temp_mean")]),
            part(PART, "umbrella", "classification", known,
                 [n for n in columns if n not in known]),
        ]},
    }
    for name in ("1 段目", PART):
        single = ml_quest.attach_data(
            ml_quest.part_problem(problem, name), data
        )
        problem = ml_quest.merge_part(problem, name, single)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    file = path / "problem.yaml"

    return file


def test_decisive_rule() -> None:
    """
    1 つの列の値の範囲で目的変数が決まるかを調べることを確かめる関数

    Returns
    ----------
    None
    """
    # rain で決まる umbrella. 境目の値と, 他の列は決めない
    frame = weather()
    rule = decisive_rule(frame["rain"], frame["umbrella"])
    assert rule is not None and rule["misses"] == 0
    assert [run["label"] for run in rule["runs"]] == ["0", "1"]
    assert rule["runs"][0]["high"] == 0.5 and rule["runs"][1]["low"] == 1.0
    assert decisive_rule(frame["temp_mean"], frame["umbrella"]) is None

    # 文の列, 少ない行, 偏ったクラスの少ないクラスを外すだけの列は調べない
    assert decisive_rule(frame["date"], frame["umbrella"]) is None
    assert decisive_rule(frame["rain"][:20], frame["umbrella"][:20]) is None
    rare = pd.Series([0] * 997 + [1] * 3)
    assert decisive_rule(pd.Series(range(1000)) % 7, rare) is None

    # 表から求める文. 回帰と先へずらすレシピでは調べない
    recipe = {"target": "umbrella", "task": "classification", "steps": []}
    found = decisive_columns(frame, recipe)
    assert [item["column"] for item in found] == ["rain"]
    assert found[0]["rule"].startswith(
        "rain が 1 以上なら umbrella は 1、0.5 以下なら 0 です。"
    )
    assert "300 行の全てで一致します。" in found[0]["rule"]
    assert decisive_columns(frame, {**recipe, "task": "regression"}) == []
    assert decisive_columns(
        frame, {**recipe, "steps": [{"op": "lead", "horizon": 3}]}
    ) == []


def test_decisive_rewritten() -> None:
    """
    目的変数を書き換える条件の手順のとき, 書き換えた後の目的変数で目的変数を
    決める列を調べることを確かめる関数

    Returns
    ----------
    None
    """
    # 数の売上と, 売上が 1000 以上かを表す列 (big). price は無関係な列
    generator = np.random.default_rng(0)
    sales = np.round(generator.uniform(0, 2000, 500), 1)
    frame = pd.DataFrame({
        "big": np.where(sales >= 1000, "yes", "no"),
        "price": np.round(generator.normal(50, 10, 500), 1),
        "sales": sales,
    })
    rewrite = {"op": "condition", "column": "sales", "compare": ">=",
               "value": 1000}
    recipe = {"target": "sales", "task": "classification",
              "steps": [rewrite]}

    # 書き換えた後の 2 クラスで調べ, big が決める列になる
    found = decisive_columns(frame, recipe)
    assert [item["column"] for item in found] == ["big"]
    assert found[0]["rule"].startswith(
        "big が yes なら sales は 1、no なら 0 です。"
    )

    # name に目的変数を書いても同じ. 書き換えなければ数のままで調べない
    named = {**recipe, "steps": [{**rewrite, "name": "sales"}]}
    assert decisive_columns(frame, named) == found
    plain = {**recipe, "steps": []}
    assert decisive_columns(frame, plain) == []

    # 目的変数を書き換えない条件の手順は, 今までどおり
    other = {**recipe, "steps": [{"op": "condition", "column": "price",
                                  "compare": ">", "value": 50}]}
    assert decisive_columns(frame, other) == decisive_columns(frame, plain)
    weather_frame = weather()
    umbrella = {"target": "umbrella", "task": "classification",
                "steps": [{"op": "condition", "column": "temp_mean",
                           "compare": ">", "value": 10, "name": "warm"}]}
    assert [item["column"] for item in decisive_columns(
        weather_frame, umbrella
    )] == ["rain"]

    # 条件の手順が 2 つ続くときは順にかける (1 と 0 を入れ替える)
    swap = {"op": "condition", "column": "sales", "compare": "==",
            "value": 0}
    twice = {**recipe, "steps": [rewrite, swap]}
    found = decisive_columns(frame, twice)
    assert [item["column"] for item in found] == ["big"]
    assert "yes なら sales は 0" in found[0]["rule"]


def test_decisive_rewritten_fallback() -> None:
    """
    書き換える条件の手順をかけられないときと, その前に目的変数の値を変えうる
    手順があるときは, 元の目的変数で調べることを確かめる関数

    Returns
    ----------
    None
    """
    # 元の目的変数 (umbrella) では rain が決める列になる表
    frame = weather()
    plain = {"target": "umbrella", "task": "classification", "steps": []}
    expected = decisive_columns(frame, plain)
    assert [item["column"] for item in expected] == ["rain"]

    # かけられない手順 (数と文字列は比べられない)
    broken = {**plain, "steps": [{"op": "condition", "column": "umbrella",
                                  "compare": "<", "value": "many"}]}
    assert decisive_columns(frame, broken) == expected

    # 前に目的変数の型を変える手順. 元の列にかけると全ての行が 0 になる
    # ので, 書き換えずに元の目的変数で調べる
    flip = {"op": "condition", "column": "umbrella", "compare": "==",
            "value": "0", "positive": "dry", "negative": "wet"}
    cast = {"op": "cast", "columns": ["umbrella"], "to": "str"}
    casted = {**plain, "steps": [cast, flip]}
    assert decisive_columns(frame, casted) == expected

    # auto の手順と, 書き換えた後の手順は目的変数を変えない
    later = {**plain, "steps": [
        {"op": "standardize", "columns": "auto"},
        {**flip, "value": 0}, cast,
    ]}
    found = decisive_columns(frame, later)
    assert [item["column"] for item in found] == ["rain"]
    assert found != expected and "dry" in found[0]["rule"]


def test_decisive_rewritten_sampled(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    行の名前が重なる大きな表でも, 書き換えた後の目的変数と表で同じ行を
    選ぶことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        調べる行の上限を小さくするため

    Returns
    ----------
    None
    """
    # 行の名前が全て 0 で, 目的変数に欠損がある表 (条件の手順が欠損の行を
    # 欠損に戻す所も通す). 調べる行の上限を表より小さくする
    monkeypatch.setattr(usage, "DECISIVE_SAMPLE", 300)
    generator = np.random.default_rng(1)
    sales = np.round(generator.uniform(0, 2000, 500), 1)
    sales[:5] = np.nan
    frame = pd.DataFrame({
        "big": np.where(sales >= 1000, "yes", "no"),
        "sales": sales,
    }, index=[0] * 500)
    recipe = {"target": "sales", "task": "classification", "steps": [
        {"op": "condition", "column": "sales", "compare": ">=",
         "value": 1000},
    ]}
    found = decisive_columns(frame, recipe)
    assert [item["column"] for item in found] == ["big"]
    # 選んだ 300 行のうち, 目的変数が欠損の 3 行を除いた全てで一致する
    # (表と目的変数で違う行を選ぶと一致しない)
    assert "297 行の全てで一致します。" in found[0]["rule"]


def churn(rows: int = 1000) -> pd.DataFrame:
    """
    解約の表を作る関数 (churned は plan から作った列)

    Parameters
    ----------
    rows: int = 1000
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        plan (答えから作った列), code (20 種のコードが 3 クラスにまとまる
        列), strong (97% が一致する列), status (一部のクラスだけが決まる
        列), name (2 回ずつ出る名前で, 同じ名前は同じクラス), usage,
        churned の表
    """
    # 3 クラスの目的変数
    generator = np.random.default_rng(0)
    churned = generator.choice(["yes", "no", "maybe"], rows, p=[0.3, 0.5, 0.2])
    plan = pd.Series(churned).map(
        {"yes": "premium", "no": "basic", "maybe": "trial"}
    )

    # 20 種のコードを 3 クラスに分け, クラスの中で無作為に選ぶ
    pools = {"yes": [f"A{n}" for n in range(7)],
             "no": [f"B{n}" for n in range(7)],
             "maybe": [f"C{n}" for n in range(6)]}
    code = [generator.choice(pools[label]) for label in churned]

    # 3% の行だけ別のクラスの値にした列
    strong = plan.copy()
    flipped = generator.random(rows) < 0.03
    strong[flipped] = generator.choice(["premium", "basic", "trial"],
                                       int(flipped.sum()))
    strong[flipped & (strong == plan)] = "other"

    # 手続き中なら必ず yes. 他の値には 3 クラスが散らばる
    status = generator.choice(["利用中", "休止"], rows).astype(object)
    status[(churned == "yes") & (generator.random(rows) < 0.5)] = "手続き中"

    # 2 回ずつ出る名前 (同じ名前は同じクラス)
    order = np.argsort(churned, kind="stable")
    name = np.empty(rows, dtype=object)
    name[order] = [f"user{index // 2}" for index in range(rows)]
    frame = pd.DataFrame({
        "plan": plan, "code": code, "strong": strong, "status": status,
        "name": name, "usage": np.round(generator.normal(10, 3, rows), 1),
        "churned": churned,
    })

    return frame


def test_decisive_categories() -> None:
    """
    文字列とカテゴリの列は, 値ごとに目的変数が決まる列だけを止めることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 答えから作った列と, コードがクラスにまとまる列は止める
    frame = churn()
    recipe = {"target": "churned", "task": "classification", "steps": []}
    found = {item["column"]: item for item in decisive_columns(frame, recipe)}
    assert list(found) == ["plan", "code"]
    assert found["plan"]["rule"] == (
        "plan が basic なら churned は no、premium なら yes、trial なら "
        "maybe です。1,000 行の全てで一致します。"
    )
    assert found["code"]["rule"].startswith(
        "code の値ごとに、churned の値が 1 つに決まります。"
    )
    assert found["plan"]["message"] == (
        found["plan"]["rule"] + "churned は plan から作った列かもしれません。"
        "予測するときに plan の値がまだ分からないなら、学習に使う列から plan"
        " を削除してください。学習に使うと、検証では良く当たって見えても実際"
        "には使えません。分かるなら機械学習は要らず、plan と churned の"
        "対応表で答えが出ます。その場合は問題の設定に戻り、機械学習を使うかを"
        "見直してください。"
    )
    assert found["plan"]["kind"] == "value"

    # カテゴリの型の列も同じ. 数の列の文は今までどおり
    typed = frame.astype({"plan": "category"})
    assert "plan" in [item["column"]
                      for item in decisive_columns(typed, recipe)]
    rule = decisive_rule(frame["plan"], frame["churned"])
    assert rule is not None and rule["misses"] == 0
    assert [group["label"] for group in rule["groups"]] == [
        "no", "yes", "maybe"
    ]

    # 97% 一致, 一部のクラスだけ決まる, 値の種類が多い列は止めない
    assert decisive_rule(frame["strong"], frame["churned"]) is None
    assert decisive_rule(frame["status"], frame["churned"]) is None
    assert decisive_rule(frame["name"], frame["churned"]) is None

    # わずかな食い違い (0.2% 以下) は止め, 日時の列は調べない
    near = frame.copy()
    near.loc[near["plan"] != "trial", "plan"] = near["plan"].where(
        near.index >= 2, "trial"
    )
    found = {item["column"]: item for item in decisive_columns(near, recipe)}
    assert "1,000 行のうち 998 行で一致します。" in found["plan"]["rule"]
    dates = pd.Series(pd.date_range("2024-01-01", periods=len(frame)))
    assert decisive_rule(dates, frame["churned"]) is None


def test_decisive_missing() -> None:
    """
    欠損の有無で目的変数が決まる列を止め, 欠損の行を除いて調べたときは
    除いたと分かる文にすることを確かめる関数

    Returns
    ----------
    None
    """
    # 解約した行にだけ理由と日数が入る列 (解約したかの 2 クラス)
    frame = churn()
    frame["churned"] = frame["churned"].replace({"maybe": "no"})
    churned = frame["churned"] == "yes"
    generator = np.random.default_rng(1)
    frame["reason"] = np.where(
        churned, generator.choice(["price", "service"], len(frame)), None
    )
    frame["days"] = np.where(
        churned, generator.integers(1, 90, len(frame)), np.nan
    )
    recipe = {"target": "churned", "task": "classification", "steps": []}
    found = {item["column"]: item for item in decisive_columns(frame, recipe)}
    reason = found["reason"]["rule"]
    assert reason.startswith("reason が欠損なら churned は no、")
    assert reason.endswith(" なら yes です。1,000 行の全てで一致します。")
    assert found["days"]["rule"] == (
        "days に値があれば churned は yes、欠損なら no です。1,000 行の全て"
        "で一致します。"
    )

    # 欠損の多い列は, 残りの行で決まれば, 除いた行の数と分かる文にする
    sparse = frame[["plan", "churned"]].copy()
    sparse.loc[sparse.index[100:], "plan"] = None
    rule = decisive_columns(sparse, recipe)[0]["rule"]
    assert "plan が欠損の行を除いた 100 行の全てで一致します。" in rule


def test_decisive_groups_and_dates() -> None:
    """
    値の種類が多い列は同じ値の行ごとに決まると言い, 日付の文字列の列は
    調べないことを確かめる関数

    Returns
    ----------
    None
    """
    # 顧客ごとに解約が決まる表 (200 人が 5 行ずつ)
    generator = np.random.default_rng(2)
    answer = generator.choice(["yes", "no"], 200)
    frame = pd.DataFrame({
        "customer_id": [f"u{index:03d}" for index in range(200)] * 5,
        "date": pd.date_range("2024-01-01", periods=200).strftime(
            "%Y/%m/%d"
        ).tolist() * 5,
        "churned": list(answer) * 5,
    })
    recipe = {"target": "churned", "task": "classification", "steps": []}
    found = decisive_columns(frame, recipe)
    assert [item["column"] for item in found] == ["customer_id"]
    item = found[0]
    assert item["rule"] == (
        "customer_id が同じ行は、churned も同じです。1,000 行の全てで"
        "一致します。"
    )
    assert item["guess"] == "" and item["kind"] == "group"
    assert "から作った列" not in item["message"]
    assert (
        "同じ customer_id の行が学習用と検証用に分かれると、答えが漏れます。"
        "検証では良く当たって見えても、表に無い customer_id の予測には使え"
        "ません。「目的と分割」のグループの列を customer_id にすると、同じ "
        "customer_id の行が分かれなくなります。"
    ) in item["message"]

    # 答えから作った 25 種の理由コード (1 つの値に行が多い) は, 同じ値の
    # 行ごとと言わず, 作った列と推す
    codes = pd.Series([f"R{index % 25:02d}" for index in range(1000)])
    labels = codes.map(lambda code: "yes" if code < "R12" else "no")
    found = decisive_columns(
        pd.DataFrame({"reason": codes, "churned": labels}), recipe
    )
    assert found[0]["kind"] == "value"
    assert "churned は reason から作った列かもしれません。" in (
        found[0]["message"]
    )

    # 日付の文字列は, 形を変えても調べない. 日付に見えないコードは調べる
    for form in ("%Y-%m-%d", "%Y年%m月%d日", "%m/%d/%Y"):
        dates = pd.Series(pd.date_range("2024-01-01", periods=200).strftime(
            form
        ).tolist() * 5)
        assert decisive_rule(dates, frame["churned"]) is None, form
    codes = frame["customer_id"].str.replace("u", "2024-", regex=False)
    assert decisive_rule(codes, frame["churned"]) is not None

    # 日と時刻を日本語で書いた値も, 読み込みと同じく日時とみなす
    stamps = pd.Series([f"2024年1月{day % 28 + 1}日 12時30分"
                        for day in range(1000)])
    daily = pd.Series(["yes" if day % 28 < 14 else "no"
                       for day in range(1000)])
    assert decisive_rule(stamps, daily) is None
    assert decisive_rule(stamps.str.replace("年", "Y"), daily) is not None

    # 時刻だけの列も, 読み込みと同じく日時とみなす
    clock = pd.Series([f"{index % 24:02d}:30" for index in range(1000)])
    hours = pd.Series(np.where(clock < "12:00", "yes", "no"))
    assert decisive_rule(clock, hours) is None
    assert decisive_rule(clock, hours, dated=True) is not None

    # 点で区切ったコードは日時とみなさない (読み込みと同じ決まり)
    for dotted in ([f"1.{index % 5}.10" for index in range(1000)],
                   [f"1999.{index % 5}" for index in range(1000)]):
        values = pd.Series(dotted)
        labels = pd.Series(np.where(values < dotted[2], "yes", "no"))
        assert decisive_rule(values, labels) is not None, dotted[0]


def test_decisive_dated() -> None:
    """
    設定を渡して読んだ表だけで, 日付の文字列の列を日時として除くことを
    確かめる関数

    Returns
    ----------
    None
    """
    # 日ごとに決まる目的変数と, 日付の文字列の列
    days = pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "day": list(days) * 25,
        "churned": ["yes" if index % 40 < 20 else "no"
                    for index in range(1000)],
    })
    recipe = {"target": "churned", "task": "classification", "steps": []}

    # 設定 (kind) を渡して読んだ表は, 文字列のまま残った日付を除く
    data = ml_eda.Data(kind="table", frame=frame,
                       source={"options": {"kind": "table"}})
    assert all_decisive(data, "dated-0", recipe, None) == []

    # 渡さずに読んだ表は, 日付なら既に日時の型なので, 文字列の列を調べる
    plain = ml_eda.Data(kind="table", frame=frame, source={"options": {}})
    found = all_decisive(plain, "dated-1", recipe, None)
    assert [item["column"] for item in found] == ["day"]
    assert decisive_columns(frame, recipe) == []
    assert decisive_columns(frame, recipe, dated=True) != []


def test_decisive_encoded() -> None:
    """
    one_hot と label_encode の後でも, 学習に使う列と元の列を突き合わせて
    目的変数を決める列を返すことを確かめる関数

    Returns
    ----------
    None
    """
    # 自動の手順と同じ形 (細かい列は番号, 少ない列はワンホット)
    data = ml_eda.Data(kind="table", frame=churn())
    for index, (encode, hot) in enumerate([
        (["code"], ["plan", "strong", "status"]),
        (["plan", "code"], ["strong"]),
    ]):
        recipe = {"target": "churned", "task": "classification", "steps": [
            {"op": "drop_columns", "columns": ["name"]},
            {"op": "label_encode", "columns": encode},
            {"op": "one_hot", "columns": hot},
            {"op": "standardize", "columns": "auto"},
        ]}
        prepared = ml_eda.prepare(data, recipe, read_items=False)
        assert "plan" not in prepared.features or index == 1
        found = decisive_used(data, f"encoded-{index}", recipe, prepared,
                              None)
        assert [item["column"] for item in found] == ["plan", "code"]

    # 削除すれば返さない
    recipe = {"target": "churned", "task": "classification", "steps": [
        {"op": "drop_columns", "columns": ["name", "plan", "code"]},
        {"op": "one_hot", "columns": ["strong", "status"]},
    ]}
    prepared = ml_eda.prepare(data, recipe, read_items=False)
    assert decisive_used(data, "encoded-2", recipe, prepared, None) == []


def start(client: TestClient, file: Path) -> tuple[str, dict[str, Any]]:
    """
    2 段目から始め, データの ID と保存したレシピを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    file: Path
        problem.yaml

    Returns
    ----------
    started: tuple[str, dict[str, Any]]
        データの ID とレシピ
    """
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    recipe = client.get(f"/api/sources/{source}/recipe").json()

    return source, recipe


def test_known_but_dropped(client: TestClient, tmp_path: Path) -> None:
    """
    問題で分かる列にした rain をレシピで削除していれば食い違いとして聞き,
    rain は目的変数を決めるので分からない列に戻す答えだけを出し, 反映で
    分からない列に移すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分からない列だった rain を削除する雛形から始め, 問題で分かる列にする
    links = ["temp_mean", "humidity", "pressure"]
    file = umbrella_problem(tmp_path, links)
    source, recipe = start(client, file)
    assert "rain" in recipe["steps"][0]["columns"]
    umbrella_problem(tmp_path, [*links, "rain"])
    url = f"/api/sources/{source}/problem"
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    choices = {item["column"]: item for item in checked["choices"]}
    assert choices["rain"]["options"] == ["unknown"]
    assert "rain が 1 以上なら umbrella は 1" in choices["rain"]["message"]

    # 選べない答えと, 選ばない反映は 409. 分からない列にすると問題が変わる
    version = checked["version"]
    assert client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"rain": "known"}, "version": version,
    }).status_code == 409
    written = client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"rain": "unknown"}, "version": version,
    })
    assert written.status_code == 200, written.text
    assert "rain を予測の時点で分からない列にした" in written.json()["changes"]
    saved = ml_quest.part_problem(ml_quest.load_problem(file), PART)
    assert "rain" not in ml_quest.active_value(saved, "information.known")
    assert "rain" in ml_quest.active_value(saved, "information.unknown")
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["choices"] == []


def test_known_but_dropped_plain(
    client: TestClient, tmp_path: Path
) -> None:
    """
    目的変数を決めない分かる列を削除していれば, レシピで使うか分からない
    列に戻すかを聞くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分かる列の humidity を削除するレシピ
    file = umbrella_problem(tmp_path, ["temp_mean", "humidity", "pressure"])
    source, recipe = start(client, file)
    recipe["steps"][0]["columns"].append("humidity")
    checked = client.post(
        f"/api/sources/{source}/problem/check", json={"recipe": recipe}
    ).json()
    choices = {item["column"]: item for item in checked["choices"]}
    assert choices["humidity"]["options"] == ["use", "unknown"]
    assert "レシピで削除しているので" in choices["humidity"]["message"]


def test_decisive_used(client: TestClient, tmp_path: Path) -> None:
    """
    目的変数を決める列を学習に使うレシピは, 前と後の様子で知らせ,
    問題の反映と学習のプロジェクトへの書き出しを止め, 前の段が予測しない
    列であることも知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # rain を分かる列にした問題で, rain の削除を外したレシピ
    links = ["temp_mean", "humidity", "pressure"]
    file = umbrella_problem(tmp_path, [*links, "rain"])
    source, recipe = start(client, file)
    for step in recipe["steps"]:
        if step["op"] == "drop_columns":
            step["columns"] = [n for n in step["columns"] if n != "rain"]

    # 前と後の様子
    steps = len(recipe["steps"])
    preview = client.post(f"/api/sources/{source}/preview", json={
        "recipe": recipe, "upto": steps
    }).json()
    assert [item["column"] for item in preview["decisive_columns"]] == [
        "rain"
    ]
    assert "学習に使う列から rain を削除してください。" in (
        preview["decisive_columns"][0]["message"]
    )

    # 問題との食い違い (エラーと, 前の段が予測しない列の注意)
    checked = client.post(
        f"/api/sources/{source}/problem/check", json={"recipe": recipe}
    ).json()
    levels = {item["level"]: item["message"] for item in checked["conflicts"]}
    assert "rain の値だけで目的変数 umbrella が決まるので" in levels["error"]
    assert "rain は「1 段目」が予測しない列です。" in levels["warning"]
    assert client.post(f"/api/sources/{source}/problem/write", json={
        "recipe": recipe, "version": checked["version"],
    }).status_code == 409

    # 学習のプロジェクトへの書き出し
    project = tmp_path / "proj"
    project.mkdir()
    whole = ml_quest.load_problem(file)
    whole["ml"]["parts"][1]["project"] = {
        "path": str(project), "dataset": str(project / "data" / "dataset")
    }
    ml_quest.save_problem(whole, file.parent)
    refused = client.post(f"/api/sources/{source}/export_project", json={
        "recipe": recipe
    })
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        "学習に使う列 (rain) の値で目的変数が決まるので、書き出せません。"
        "「決めてほしいこと」で rain を削除してください。"
    )
    assert not (project / "data" / "dataset").exists()


def test_group_answer(client: TestClient, tmp_path: Path) -> None:
    """
    レシピのグループの分割の列を, 問題で相手をまとめる列を決めていない
    ときだけ問題に答え, 前と後の様子で問題の相手をまとめる列を返すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 問題で決めていない (前と後の様子は None)
    links = ["temp_mean", "humidity", "pressure"]
    file = umbrella_problem(tmp_path, links)
    source, recipe = start(client, file)
    preview = client.post(f"/api/sources/{source}/preview", json={
        "recipe": recipe, "upto": len(recipe["steps"])
    }).json()
    assert preview["problem_group"] is None

    # グループの分割にすると, 反映で同じ列を答える (食い違いの注意は消す)
    grouped = {**recipe, "split": {
        **recipe["split"], "method": "stratified_group", "column": "humidity"
    }}
    checked = client.post(
        f"/api/sources/{source}/problem/check", json={"recipe": grouped}
    ).json()
    assert "相手をまとめる列を humidity に反映した" in checked["changes"]
    assert not [item for item in checked["conflicts"]
                if item["id"] == "ml.parts.0.group_column"]

    # 手順で作った列と時刻で分ける列は答えず, 食い違いの注意を残す
    made = {**grouped, "steps": [*recipe["steps"], {
        "op": "condition", "column": "humidity", "compare": ">=",
        "value": 60, "name": "humid",
    }]}
    for column, sent in (("humid", made), ("date", grouped)):
        sent = {**sent, "split": {**sent["split"], "column": column}}
        response = client.post(
            f"/api/sources/{source}/problem/check", json={"recipe": sent}
        )
        assert response.status_code == 200, response.text
        checked_other = response.json()
        assert not [text for text in checked_other["changes"]
                    if "相手をまとめる" in text], column
        assert [item for item in checked_other["conflicts"]
                if item["id"] == "ml.parts.0.group_column"], column

    # 反映すると, 始めた 2 段目にだけ答える
    before = ml_quest.load_problem(file)["ml"]["parts"][0]
    written = client.post(f"/api/sources/{source}/problem/write", json={
        "recipe": grouped, "version": checked["version"],
        "choices": {item["column"]: "known" if "known" in item["options"]
                    else item["options"][0]
                    for item in checked["choices"]},
    })
    assert written.status_code == 200, written.text
    saved = ml_quest.load_problem(file)["ml"]["parts"]
    assert saved[1]["group_column"] == "humidity"
    assert saved[0] == before

    # 問題で決めていれば答えず, 前と後の様子で返す
    whole = ml_quest.load_problem(file)
    whole["ml"]["parts"][1]["group_column"] = "pressure"
    ml_quest.save_problem(whole, file.parent)
    checked = client.post(
        f"/api/sources/{source}/problem/check", json={"recipe": grouped}
    ).json()
    assert not [text for text in checked["changes"] if "相手をまとめる" in text]
    preview = client.post(f"/api/sources/{source}/preview", json={
        "recipe": recipe, "upto": len(recipe["steps"])
    }).json()
    assert preview["problem_group"] == "pressure"


def test_decisive_kinds() -> None:
    """
    2 値の列は止め, 近いが一致しない列, 行番号, 年の列は止めず, タスクが
    空なら渡したタスクを使うことを確かめる関数

    Returns
    ----------
    None
    """
    # 目的変数で並べた表 (行番号と年は, 並べた順に増える)
    frame = weather().sort_values("umbrella").reset_index(drop=True)
    frame["no"] = range(1, len(frame) + 1)
    frame["year"] = [2020 + index * 5 // len(frame)
                     for index in range(len(frame))]
    frame["flag"] = frame["umbrella"] * 1
    noisy = frame["umbrella"].copy()
    noisy.iloc[: len(frame) // 10] = 1 - noisy.iloc[: len(frame) // 10]
    frame["near"] = noisy
    recipe = {"target": "umbrella", "task": "classification", "steps": []}
    found = [item["column"] for item in decisive_columns(frame, recipe)]
    assert found == ["rain", "flag"]

    # 行番号を混ぜても, ほぼ全て異なり差がそろうなら連番
    shuffled = frame.sample(frac=1, random_state=1).reset_index(drop=True)
    found = [item["column"] for item in decisive_columns(shuffled, recipe)]
    assert "no" not in found and "rain" in found

    # タスクを決めていない (空か none) なら, 渡したタスク (問題のタスク)
    # を使い, 無ければ調べない
    empty = {**recipe, "task": None}
    assert decisive_columns(frame, empty) == []
    assert decisive_columns(frame, {**recipe, "task": "none"}) == []
    assert decisive_columns(
        frame, {**recipe, "task": "none"}, "classification"
    ) != []
    assert decisive_columns(frame, empty, "regression") == []
    assert decisive_columns(frame, empty, "classification") != []

    # 目的変数を条件の手順で作るなら, 元の列
    made = {**recipe, "target": "wet", "steps": [{
        "op": "condition", "column": "rain", "compare": ">=", "value": 1,
        "name": "wet",
    }]}
    found_made = decisive_columns(frame, made)
    assert [item["column"] for item in found_made] == ["rain"]
    assert "レシピの手順で rain から作っています" in found_made[0]["rule"]
    assert "かもしれません" not in found_made[0]["message"]


def test_decisive_sorted() -> None:
    """
    目的変数を決める列の値の順に並べた表でも, 値の種類が多い整数の列を連番と
    せずに見つけ, 本当の連番は除き, 行を並べ替えても同じ列を返すことを
    確かめる関数

    Returns
    ----------
    None
    """
    # rain の昇順に並べた表. 雨の量を 10 倍した整数の列と, 差のそろわない
    # 全て異なる整数は, どちらも rain と同じ順に増える
    frame = weather().sort_values("rain", kind="stable").reset_index(
        drop=True
    )
    frame["rain_tenth"] = (frame["rain"] * 10).astype(int)
    steps = np.random.default_rng(1).integers(1, 6, len(frame))
    frame["rain_rank"] = np.cumsum(steps)
    frame["no"] = range(len(frame))
    frame["code"] = range(1000, 1000 + 10 * len(frame), 10)
    recipe = {"target": "umbrella", "task": "classification", "steps": []}
    found = [item["column"] for item in decisive_columns(frame, recipe)]
    assert found == ["rain", "rain_tenth", "rain_rank"]

    # 行を並べ替えても同じ列
    for seed in range(3):
        shuffled = frame.sample(frac=1, random_state=seed).reset_index(
            drop=True
        )
        assert [item["column"] for item
                in decisive_columns(shuffled, recipe)] == found


def test_is_sequence() -> None:
    """
    値がほぼ全て異なり, 差がそろう整数の列だけを連番とし, 行の順で
    判定が変わらないことを確かめる関数

    Returns
    ----------
    None
    """
    generator = np.random.default_rng(0)
    rows = 200
    columns = {
        # 行番号, 10 刻みの ID, 1 行だけ抜けた行番号
        "no": (pd.Series(range(rows)), True),
        "code": (pd.Series(range(0, 10 * rows, 10)), True),
        "gap": (pd.Series([*range(100), *range(101, rows + 1)]), True),
        # 同じ値の行が多い列, 差のそろわない列, 小数, 真偽値, 文字列
        "count": (pd.Series(generator.integers(0, 50, rows)), False),
        "spread": (pd.Series(np.cumsum(generator.integers(1, 6, rows))),
                   False),
        "real": (pd.Series(np.arange(rows) + 0.5), False),
        "flag": (pd.Series([True, False] * (rows // 2)), False),
        "name": (pd.Series([f"id{index}" for index in range(rows)]),
                 False),
    }
    for name, (values, expected) in columns.items():
        assert is_sequence(values) is expected, name

        # 並べ替えても, 小さい順に並べても同じ判定
        shuffled = values.sample(frac=1, random_state=0)
        assert is_sequence(shuffled) is expected, name
        if name not in ("flag", "name"):
            assert is_sequence(values.sort_values()) is expected, name

    # 年のように同じ値の行が多い列は, 順に増えても連番としない
    years = pd.Series(sorted(generator.integers(2000, 2010, rows)))
    assert not is_sequence(years)

    # 欠損を含む連番と, 負の値の連番は連番
    missing = pd.Series(range(rows), dtype=float)
    missing.iloc[::20] = np.nan
    assert is_sequence(missing)
    assert is_sequence(pd.Series(range(-100, 100)))

    # 10 行の表. 10 行の連番は連番で, 1 つ欠けると連番としない
    assert is_sequence(pd.Series(range(10)))
    assert not is_sequence(pd.Series([*range(5), *range(6, 11)]))

    # 欠けが 5% を超える ID (行の 1 割を抜いた行番号) は連番としない
    kept = pd.Series(range(rows))
    assert not is_sequence(kept[kept % 10 != 3])

    # 値が 2 つだけの列は連番としない
    assert not is_sequence(pd.Series([0, 1] * (rows // 2)))
    assert not is_sequence(pd.Series([3, 7] * (rows // 2)))

    # 一番多い差が 2 つある (1 と 2 が半分ずつ) 列は連番としない
    assert not is_sequence(pd.Series(np.cumsum([1, 2] * (rows // 2))))


def test_number_text() -> None:
    """
    境目の値を指数の形にせずに書くことを確かめる関数

    Returns
    ----------
    None
    """
    assert number_text(1000000.0) == "1000000"
    assert number_text(1.0) == "1"
    assert number_text(0.5) == "0.5"
    assert number_text(-2.25) == "-2.25"


def test_chain_gap(tmp_path: Path) -> None:
    """
    前の段が予測しない列を後ろの段で使うときだけ注意を返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # つなぎのある 2 段目で rain を使うレシピ
    file = umbrella_problem(tmp_path, ["temp_mean", "humidity", "pressure"])
    whole = ml_quest.load_problem(file)
    problem = ml_quest.part_problem(whole, PART)
    recipe = {"target": "umbrella",
              "steps": [{"op": "drop_columns", "columns": ["date"]}]}
    found = chain_gap(whole, PART, problem, recipe)
    assert found is not None and found["level"] == "warning"
    assert found["message"].startswith(
        "rain は「1 段目」が予測しない列です。"
    )

    # 削除すれば出さない. 1 段目と, 段を選んでいないときも出さない
    dropped = {**recipe, "steps": [
        {"op": "drop_columns", "columns": ["date", "rain"]}
    ]}
    assert chain_gap(whole, PART, problem, dropped) is None
    first = ml_quest.part_problem(whole, "1 段目")
    assert chain_gap(whole, "1 段目", first, recipe) is None
    assert chain_gap(whole, None, problem, recipe) is None


def test_task_from_problem(client: TestClient, tmp_path: Path) -> None:
    """
    レシピのタスクが空なら問題の設定のタスクで調べ, 問題のタスクだけを
    変えても, 前と後の様子と学習に使う列の確認が古い結果を返さないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # rain を使い, タスクを空にしたレシピ
    links = ["temp_mean", "humidity", "pressure"]
    file = umbrella_problem(tmp_path, [*links, "rain"])
    source_id, recipe = start(client, file)
    recipe["task"] = "none"
    for step in recipe["steps"]:
        if step["op"] == "drop_columns":
            step["columns"] = [n for n in step["columns"] if n != "rain"]
    steps = len(recipe["steps"])
    source = SourceStore(tmp_path / "home").get(source_id)
    assert source is not None

    def found() -> tuple[list[str], list[str]]:
        # 書き出しと進捗が使う確認を先に (前と後の様子はキャッシュした結果を
        # 書き直すので), 次に前と後の様子
        issues = feature_issues(source, recipe) or {}
        preview = client.post(f"/api/sources/{source_id}/preview", json={
            "recipe": recipe, "upto": steps
        }).json()
        shown = [item["column"] for item in preview["decisive_columns"]]
        return shown, list(issues.get("decisive") or [])

    # 問題のタスクが分類なら止め, 回帰に変えると両方とも止めない (読み
    # 込んだデータをキャッシュするために, 先に前と後の様子を 1 回求める)
    client.post(f"/api/sources/{source_id}/preview", json={
        "recipe": recipe, "upto": steps
    })
    assert found() == (["rain"], ["rain"])
    whole = ml_quest.load_problem(file)
    whole["ml"]["parts"][1]["task"] = "regression"
    ml_quest.save_problem(whole, file.parent)
    assert found() == ([], [])
