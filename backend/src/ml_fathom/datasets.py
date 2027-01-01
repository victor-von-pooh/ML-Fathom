import datetime as dt
from pathlib import Path
from typing import Any, Optional

import ml_eda
import yaml
from ml_eda import (
    DATASET_FORMAT_VERSION,
    GRAPHS_FORMAT_VERSION,
    ITEMS_FORMAT_VERSIONS,
    MATERIALS_FORMAT_VERSION,
)

from ml_fathom.items import mark_local
from ml_fathom.jsonable import to_json
from ml_fathom.unexpected import message_of

# 一覧に出す項目の欄 (steps はバージョン 3 でかけた中身の手順. バージョン 2 は
# 無し)
ENTRY_FIELDS = (
    "kind", "role", "units", "convention", "shape", "formats", "steps"
)


def with_local(model: dict[str, Any]) -> dict[str, Any]:
    """
    model_inputs の結果の入力に, 手元のディレクトリの学習済みのモデルの印
    (local) を付ける関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果 (書き換える)

    Returns
    ----------
    model: dict[str, Any]
        同じ辞書
    """
    mark_local(model["inputs"])

    return model


def points_outside(base: Path, path: Path) -> bool:
    """
    リンクをたどった後の場所が, ディレクトリの外かを返す関数

    ML-EDA の読み込みと同じ決まりで, ディレクトリ自体もたどった後の場所と
    比べる (ディレクトリ自体のリンクは信頼する)

    Parameters
    ----------
    base: Path
        データセットのディレクトリ
    path: Path
        確かめる場所

    Returns
    ----------
    outside: bool
        たどった後の path が, たどった後の base の下に無いか (リンクが
        輪になってたどれない場合も True)
    """
    # 両方のリンクをたどってから比べる
    try:
        outside = not path.resolve().is_relative_to(base.resolve())
    except (OSError, RuntimeError):
        outside = True

    return outside


def table_summary(path: Path) -> dict[str, Any]:
    """
    バージョン 1 と 4 (1 件 = 1 行の表. 4 は 1 件に複数の入力がある) の
    データセットを一覧の 1 件にする関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ

    Returns
    ----------
    summary: dict[str, Any]
        種類, タスク, 目的の列 (target. 正解の列が複数なら最初の列), 正解の列の
        数 (target_count), 分割ごとの行数, 学習に使う列の数, モデルに
        要るもの (model_inputs の結果), 異常の検知の説明 (anomaly),
        効果の見積もりの説明 (uplift), 価格の最適化の説明 (price), 需要の
        予測の説明 (demand)
    """
    # load_dataset で読めることを確かめる
    info = ml_eda.load_dataset(path).info
    target = info.get("target")
    targets = info.get("targets") or ([target] if target else [])
    summary = {
        "form": "table",
        "kind": info.get("kind"), "task": info.get("task"),
        "target": target,
        "target_count": len(targets),
        "splits": {
            name: split.get("rows") for name, split in info["splits"].items()
        },
        "features": len(info.get("features", [])),
        "model": with_local(ml_eda.model_inputs(path)),
        # 異常の検知 (task: anomaly) の行の id の列, 正解の有る無しと分割
        # ごとの行の数 (他のタスクは None)
        "anomaly": info.get("anomaly"),
        # 効果を見積もる (task: uplift) の処置の列, 結果の種類と分割ごとの
        # 群の行の数と結果の平均 (他のタスクは None)
        "uplift": info.get("uplift"),
        # 価格の最適化 (task: price) の値段, 原価, 商品の id の列と分割
        # ごとの値段の範囲と売れた数の平均 (他のタスクは None)
        "price": info.get("price"),
        # 需要の予測 (task: demand) の商品の id, 日付, 在庫の数の列, 期間と
        # 分割ごとの発注を決める日の範囲と期間の合計の平均 (他のタスクは
        # None)
        "demand": info.get("demand"),
    }

    return summary


def items_model(
    path: Path, role: Any, parent: Optional[int] = None
) -> dict[str, Any]:
    """
    バージョン 2 とバージョン 3 のデータセットのモデルに要るものを求める関数

    群分けの表は学習に使わず ML-EDA が受け付けないので, 呼ばずに理由を
    返す. ML-EDA が求められない組も, エラーにせず理由を返す

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    role: Any
        説明の役割 (role)
    parent: Optional[int] = None
        開いた書き出し先の親の記述子 (渡すと ML-EDA が親に対してリンクを
        たどらずに読み, path の途中は使わない)

    Returns
    ----------
    model: dict[str, Any]
        model (ML-EDA の model_inputs の結果. 求められなければ None) と
        model_error (求められない理由. 求められれば None)
    """
    # 群分けの表は分析用の書き出しで, モデルの入力を持たない
    if role == "group":
        model: dict[str, Any] = {
            "model": None,
            "model_error": (
                "クラスタリングの表は学習に使わないので、モデルの入力はありません。"
            ),
        }
        return model

    # 知らない入力と正解の種類の組などは, 一覧を止めずに理由を返す
    try:
        model = {
            "model": with_local(ml_eda.model_inputs(path, parent=parent)),
            "model_error": None,
        }
    except Exception as error:  # noqa: BLE001 (理由を出して続ける)
        model = {
            "model": None, "model_error": message_of(
                error, "モデルの入力の確認に失敗しました",
                str(error) or type(error).__name__
            ),
        }

    return model


def items_summary(path: Path) -> dict[str, Any]:
    """
    バージョン 2 とバージョン 3 (入力と正解がファイルの組) のデータセットを
    一覧の 1 件にする関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ

    Returns
    ----------
    summary: dict[str, Any]
        役割, 正解 (種類, 項目, 出どころ), 項目ごとの種類と単位と
        座標の決まりと中身の手順, 分割ごとの件数, 全ての件数, 正規化, 注意,
        モデルに要るもの (model) と求められない理由 (model_error)
    """
    # load_items で読めることを確かめる (表と項目の列も)
    dataset = ml_eda.load_items(path)
    info = dataset.info
    target = info.get("target") or {}
    entries = [
        {"name": name, **{field: spec.get(field) for field in ENTRY_FIELDS}}
        for name, spec in dataset.entries.items()
    ]
    splits = {
        name: split.get("items")
        for name, split in (info.get("splits") or {}).items()
    }
    normalization = info.get("normalization")
    summary = {
        "form": "items",
        "role": info.get("role"),
        "target": {
            "kind": target.get("kind"),
            "entries": list(target.get("entries") or []),
            "origin": target.get("origin") or {"type": "unknown"},
        },
        "entries": entries,
        "splits": splits,
        "items": len(dataset.items),
        "normalization": (
            normalization.get("method")
            if isinstance(normalization, dict) else None
        ),
        "notes": [str(note) for note in info.get("notes") or []],
        **items_model(path, info.get("role")),
    }

    return summary


def graph_summary(path: Path) -> dict[str, Any]:
    """
    バージョン 5 (頂点と辺でできたグラフ) のデータセットを一覧の 1 件にする関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ

    Returns
    ----------
    summary: dict[str, Any]
        1 件が何か (unit. グラフ 1 枚なら graph, 分けない 1 枚なら whole), 分割
        ごとのグラフの枚数 (分けないなら空), 1 枚の頂点と辺の数の最小と最大,
        書き出した列の名前 (頂点, 辺, グラフごと), 注意
    """
    # load_dataset で読めることを確かめる
    info = ml_eda.load_dataset(path).info
    splits = info.get("splits") or {}
    sizes = {}
    for key, name in (("node", "nodes"), ("edge", "edges")):
        counts = [count for split in splits.values() for count in split[name]]
        if not counts:
            counts = [info["spans"][key]["count"]]
        sizes[name] = [min(counts), max(counts)]
    columns: dict[str, list[str]] = {"node": [], "edge": [], "graph": []}
    for item in info["arrays"]:
        if item.get("column") is not None:
            columns[item["per"]].append(str(item["name"]))
    summary = {
        "form": "graph",
        "unit": info["unit"],
        "splits": {name: split["graphs"] for name, split in splits.items()},
        **sizes,
        "columns": columns,
        "notes": [str(note) for note in info.get("notes") or []],
    }

    return summary


def dataset_summary(path: Path) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットを, バージョンで読み分けて一覧の 1 件にする関数

    ML-EDA の load_dataset はファイルの組のバージョンで, load_items は
    表のバージョンで止まるので, format_version を見てから読む方を選ぶ.
    読めないものも理由を付けて返す

    Parameters
    ----------
    path: Path
        datasets の下のディレクトリ

    Returns
    ----------
    summary: Optional[dict[str, Any]]
        名前, 場所, バージョン, 作った時刻と, form (table, items, graph,
        unreadable) ごとの中身. dataset.yaml の無いディレクトリは None
    """
    # dataset.yaml の無いもの (書き出し途中の一時ディレクトリなど) は除く
    summary: Optional[dict[str, Any]] = None
    file = path / "dataset.yaml"
    if path.name.startswith(".") or not file.is_file():
        return summary

    # バージョンを読んでから読み分ける (外を指すリンクの dataset.yaml は,
    # ML-EDA の load_items と同じく読まない)
    summary = {
        "name": path.name, "path": str(path), "format_version": None,
        "created_at": None,
    }
    if points_outside(path, file):
        summary.update(
            form="unreadable", unknown_version=False,
            error=(
                "dataset.yaml はデータセットのフォルダの外を指すリンク"
                "なので読みません。"
            )
        )
        return summary
    try:
        info = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        summary.update(
            form="unreadable", unknown_version=False,
            error=f"dataset.yaml を読めません: {error}"
        )
        return summary
    if not isinstance(info, dict):
        summary.update(
            form="unreadable", unknown_version=False,
            error="dataset.yaml が辞書ではありません。"
        )
        return summary
    version = info.get("format_version")
    created = info.get("created_at")
    if isinstance(created, (dt.date, dt.datetime)):
        created = created.isoformat()
    summary.update(
        format_version=version,
        created_at=None if created is None else str(created)
    )

    # バージョンは整数だけ (1.0 や true は ML-EDA も読まない)
    known = (
        DATASET_FORMAT_VERSION, *ITEMS_FORMAT_VERSIONS,
        MATERIALS_FORMAT_VERSION, GRAPHS_FORMAT_VERSION
    )
    if type(version) is not int or version not in known:
        summary.update(
            form="unreadable", unknown_version=True,
            error=(
                f"format_version {version} は組み込んだ ML-EDA が"
                f"読めるバージョン ({', '.join(str(v) for v in known)}) ではありません。"
            )
        )
        return summary
    try:
        if version in ITEMS_FORMAT_VERSIONS:
            summary.update(items_summary(path))
        elif version == GRAPHS_FORMAT_VERSION:
            summary.update(graph_summary(path))
        else:
            summary.update(table_summary(path))
    except Exception as error:  # noqa: BLE001 (1 件のエラーで一覧を止めない)
        summary.update(
            form="unreadable", unknown_version=False,
            error=message_of(
                error, "データセットの読み込みに失敗しました",
                str(error) or type(error).__name__
            )
        )
    summary = to_json(summary)

    return summary
