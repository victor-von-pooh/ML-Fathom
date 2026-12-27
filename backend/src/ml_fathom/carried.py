"""
前の問題で決めた手順を, 次の問題の始まりの手順に重ねるモジュール

前の問題で始めたときの下書き (問題の答えから作った手順) と保存した手順を比べ,
違う所を人が決めたものと見なす. それを, 次の問題の答えから作った下書きに重ねる.
下書きの方も変わっていれば, 新しい答えを取る (答えを変えたのに前の手順が残ると,
予測の時点で分からない値で学習することがあるため)
"""

from collections.abc import Collection, Mapping
from copy import deepcopy
from typing import Any, NamedTuple, Optional, TypeGuard

from ml_eda import STEP_NAMES, param_name

# 手順の並びを持つレシピの鍵 (表, 1 件ごとの前処理, 正解の手順)
STEP_LISTS = ("steps", "item_steps", "target_steps")

# 列の名前を並べる引数と, 列の名前を 1 つ書く引数
COLUMN_LISTS = ("columns", "by")
COLUMN_NAMES = ("column", "time")

# 過去の値の手順と, 何期前の値を使うかを決める引数. 移動平均はラグ幅と別の引数で, 何期
# 前から始めるかを書かなければ 1 期前からになる. そのため, 予測の時点で分かる値だけを
# 使っているかは, 3 つを合わせないと決まらない
LAG = "lag"
LAG_WIDTHS = ("lags", "windows", "gap")

# 手順の並びの他の, レシピの設定の名前 (無い鍵は OTHER_SETTING)
SETTING_NAMES = {
    "task": "タスク", "target": "目的変数", "targets": "目的変数",
    "id": "行の id の列", "treatment": "処置の列", "outcome": "結果の種類",
    "price": "値段の列", "cost": "原価の列", "product": "商品の id の列",
    "date": "日付の列", "stock": "在庫の数の列", "horizon": "先の期間の日数",
    "interval": "発注を決める日の間隔",
}
SPLIT_NAMES = {
    "method": "分割の方法", "valid": "検証用の割合", "test": "テスト用の割合",
    "seed": "分割の乱数のシード", "column": "グループの列",
    "time": "分割に使う時刻の列", "unlabeled": "正解の無い行の扱い",
}
OTHER_SETTING = "その他の設定"

# 引き継いだものを伝える文
CARRIED = "前の問題「{name}」の手順を引き継ぎました。"
CHANGED = "前の問題で変えた手順: {names}。"
ADDED = "前の問題で足した手順: {names}。"
REMOVED = "前の問題で外した手順: {names}。"
SETTINGS = "前の問題で変えた設定: {names}。"

# 引き継がなかったものを伝える文
ANSWERED = (
    "問題の設定の答えかデータが変わったので、次の項目は前の問題で決めたものに"
    "せず、今の答えに合わせました: {names}。"
)
OUTDATED = (
    "使う過去の値の範囲が今の答えで変わったので、前の問題で足した次の手順は引き"
    "継いでいません: {names}。"
)
GONE = "今のデータに無い列を、引き継いだ手順から外しました: {names}。"
UNUSED = "学習に使わない列にしたので、引き継いだ手順から外しました: {names}。"
LOST = "対象の列が無くなったので、次の手順は引き継いでいません: {names}。"
REFUSED = "前の問題「{name}」の手順は引き継いでいません。{reason}"
OTHER_TASK = "問題の種類が前と違うためです。"
OTHER_TARGET = "目的変数が前と違うためです。"
UNFIT = "今のデータと答えに合わないためです。"


# 重ねた手順. recipe はレシピ, notes は使う人に伝える文
class Laid(NamedTuple):
    recipe: dict[str, Any]
    notes: list[str]


# 重ねる間に集める名前. changed, added, removed は残った手直しのある手順,
# settings は残った設定, answered は新しい答えを取った項目, outdated は新しい答えに合わ
# ないので引き継がない手順, lost は外した手順
class Record:
    def __init__(self) -> None:
        self.changed: list[str] = []
        self.added: list[str] = []
        self.removed: list[str] = []
        self.settings: list[str] = []
        self.answered: list[str] = []
        self.outdated: list[str] = []
        self.lost: list[str] = []


def tidy(value: Any) -> Any:
    """
    比べるために, 値が None の鍵と, 当てはめた値 (state) を外す関数

    Parameters
    ----------
    value: Any
        レシピか, その一部

    Returns
    ----------
    cleaned: Any
        外した値 (元は変えない)
    """
    cleaned = value
    if isinstance(value, Mapping):
        cleaned = {
            key: tidy(item) for key, item in value.items()
            if item is not None and key != "state"
        }
    elif isinstance(value, (list, tuple)):
        cleaned = [tidy(item) for item in value]

    return cleaned


def step_name(step: Mapping[str, Any]) -> str:
    """
    手順の画面の名前を返す関数

    Parameters
    ----------
    step: Mapping[str, Any]
        手順

    Returns
    ----------
    name: str
        日本語の名前 (表に無ければ op のまま)
    """
    op = str(step.get("op"))
    name = str(STEP_NAMES.get(op, op))

    return name


def is_names(value: Any) -> TypeGuard[list[str]]:
    """
    文字だけの並びかを返す関数

    Parameters
    ----------
    value: Any
        引数の値

    Returns
    ----------
    names: bool
        文字だけの並びなら True (空の並びも)
    """
    return isinstance(value, list) and all(
        isinstance(item, str) for item in value
    )


def lay_names(
    base: list[str], mine: list[str], fresh: list[str]
) -> list[str]:
    """
    列の名前の並びに, 前の問題で足した名前と外した名前を重ねる関数

    Parameters
    ----------
    base: list[str]
        前の問題の下書きの並び
    mine: list[str]
        前の問題で保存した並び
    fresh: list[str]
        次の問題の下書きの並び

    Returns
    ----------
    names: list[str]
        下書きが同じなら保存した並び. 違えば, 新しい並びから外した名前を
        除き, 足した名前を後に続けたもの
    """
    if fresh == base:
        return list(mine)
    taken = [name for name in base if name not in mine]
    names = [name for name in fresh if name not in taken]
    names += [
        name for name in mine if name not in base and name not in names
    ]

    return names


def match_steps(
    first: list[dict[str, Any]], second: list[dict[str, Any]]
) -> dict[int, int]:
    """
    2 つの手順の並びで, 同じ手順の位置を組にする関数

    同じ種類の手順が 2 つ以上あっても取り違えないように, 中身まで同じ手順を
    先に組にする. 残りは種類が同じものを順に組にする

    Parameters
    ----------
    first: list[dict[str, Any]]
        手順の並び
    second: list[dict[str, Any]]
        比べる手順の並び

    Returns
    ----------
    pairs: dict[int, int]
        first の位置から second の位置への表 (組の無い手順は含めない)
    """
    pairs: dict[int, int] = {}
    for exact in (True, False):
        for place, step in enumerate(first):
            if place in pairs:
                continue
            used = set(pairs.values())
            found = next((
                other for other, item in enumerate(second)
                if other not in used and (
                    item == step if exact
                    else item.get("op") == step.get("op")
                )
            ), None)
            if found is not None:
                pairs[place] = found

    return pairs


def lay_values(
    base: Mapping[str, Any], mine: Mapping[str, Any],
    fresh: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str], list[str]]:
    """
    鍵ごとに, 前の問題で変えた値を新しい下書きに重ねる関数

    Parameters
    ----------
    base: Mapping[str, Any]
        前の問題の下書きの値
    mine: Mapping[str, Any]
        前の問題で保存した値
    fresh: Mapping[str, Any]
        次の問題の下書きの値

    Returns
    ----------
    laid: tuple[dict[str, Any], list[str], list[str]]
        重ねた値, 残った手直しの鍵, 新しい下書きを取った鍵
    """
    values: dict[str, Any] = {}
    kept, answered = [], []
    for key in dict.fromkeys([*mine, *fresh]):
        old, made, new = base.get(key), mine.get(key), fresh.get(key)
        names = [] if old is None else old
        value = new
        if made != old and made != new:
            if new == old:
                value = made
                kept.append(key)
            elif is_names(names) and is_names(made) and is_names(new):
                value = lay_names(names, made, new)
                kept.append(key)
            else:
                answered.append(key)
        if value is not None:
            values[key] = deepcopy(value)
    laid = (values, kept, answered)

    return laid


def step_again(
    before: dict[str, Any], step: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    前の問題で外した手順のうち, 新しい答えで入れ直す分を返す関数

    Parameters
    ----------
    before: dict[str, Any]
        前の問題の下書きの手順 (保存するまでに外したもの)
    step: dict[str, Any]
        次の問題の下書きの, 同じ手順

    Returns
    ----------
    again: Optional[dict[str, Any]]
        下書きが前と同じなら None (外したまま). 違えば新しい手順で, 列の
        削除は, 新しく増えた列だけを削除する手順
    """
    if step == before:
        return None
    if step.get("op") != "drop_columns":
        return step
    columns = lay_names(before["columns"], [], step["columns"])
    again = {**step, "columns": columns} if columns else None

    return again


def lag_widths(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    過去の値の手順ごとに, 何期前の値を使うかを集める関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        手順の並び

    Returns
    ----------
    widths: list[dict[str, Any]]
        手順ごとの LAG_WIDTHS の値
    """
    widths = [
        {key: step[key] for key in LAG_WIDTHS if key in step}
        for step in steps if step.get("op") == LAG
    ]

    return widths


def lay_steps(
    base: list[dict[str, Any]], mine: list[dict[str, Any]],
    fresh: list[dict[str, Any]], record: Record
) -> list[dict[str, Any]]:
    """
    前の問題で変えた手順を, 新しい下書きの手順の並びに重ねる関数

    順番は前の問題で保存した並びのまま. 新しい答えで増えた手順は, 下書きで
    次に来る手順の前に入れる. 何期前の値を使うかが答えで変わったら, 前の問題で決めた
    幅は, 手で足した手順のものも使わない (予測の時点で分からない値が残るため)

    Parameters
    ----------
    base: list[dict[str, Any]]
        前の問題の下書きの手順
    mine: list[dict[str, Any]]
        前の問題で保存した手順
    fresh: list[dict[str, Any]]
        次の問題の下書きの手順
    record: Record
        残った手直しの名前を書き足すもの

    Returns
    ----------
    steps: list[dict[str, Any]]
        重ねた手順
    """
    # 下書きの手順の組と, どちらの下書きにも組の無い手順どうしの組
    saved = match_steps(base, mine)
    renewed = match_steps(base, fresh)
    drafted = {place: old for old, place in saved.items()}
    by_hand = [i for i in range(len(mine)) if i not in drafted]
    by_answer = [
        i for i in range(len(fresh)) if i not in set(renewed.values())
    ]
    both = match_steps(
        [{"op": mine[i].get("op")} for i in by_hand],
        [{"op": fresh[i].get("op")} for i in by_answer],
    )
    met = {by_hand[i]: by_answer[j] for i, j in both.items()}
    moved = lag_widths(base) != lag_widths(fresh)

    # 保存した並びの順に重ねる. laid は (下書きの位置, 手順)
    laid: list[tuple[Optional[int], dict[str, Any]]] = []
    for place, step in enumerate(mine):
        old = drafted.get(place)
        if old is None and place not in met:
            if moved and step.get("op") == LAG:
                record.outdated.append(step_name(step))
                continue
            laid.append((None, deepcopy(step)))
            record.added.append(step_name(step))
            continue
        before = {"op": step.get("op")} if old is None else base[old]
        new = met.get(place) if old is None else renewed.get(old)
        if new is None:
            # 新しい答えでは要らなくなった手順
            if step != before:
                record.answered.append(step_name(step))
            continue
        merged, kept, answered = lay_values(before, step, fresh[new])
        if moved and step.get("op") == LAG:
            [widths] = lag_widths([fresh[new]])
            old_widths = [key for key in kept if key in LAG_WIDTHS]
            merged = {
                **{key: value for key, value in merged.items()
                   if key not in LAG_WIDTHS}, **deepcopy(widths)
            }
            kept = [key for key in kept if key not in LAG_WIDTHS]
            answered = [*answered, *old_widths]
        laid.append((new, merged))
        if kept:
            record.changed.append(step_name(step))
        record.answered += [
            f"「{step_name(step)}」の{param_name(key, str(step.get('op')))}"
            for key in answered
        ]

    # 前の問題で外した手順と, 新しい答えで増えた手順
    present = {new for new, _ in laid}
    adding = dict(enumerate(fresh))
    for old, new in renewed.items():
        if old in saved:
            continue
        again = step_again(base[old], fresh[new])
        if again is None:
            present.add(new)
        else:
            adding[new] = again
        names = record.removed if (
            again is None or again.get("op") == "drop_columns"
        ) else record.answered
        names.append(step_name(fresh[new]))
    for new, step in adding.items():
        if new in present:
            continue
        spot = next((
            i for i, (place, _) in enumerate(laid)
            if place is not None and place > new
        ), len(laid))
        laid.insert(spot, (new, deepcopy(step)))
    steps = [step for _, step in laid]

    return steps


def without_columns(
    steps: list[dict[str, Any]], names: Collection[str], record: Record,
    dropping: bool
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    手順の並びから, 使えない列の名前を外す関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        手順の並び
    names: Collection[str]
        外す列の名前
    record: Record
        外した手順の名前を書き足すもの
    dropping: bool
        列の削除の手順からも外すか (今のデータに無い列は, 削除もできない)

    Returns
    ----------
    cleaned: tuple[list[dict[str, Any]], list[str]]
        外した後の手順の並びと, 外した列の名前
    """
    kept, found = [], []
    for step in steps:
        if step.get("op") == "drop_columns" and not dropping:
            kept.append(step)
            continue
        used = [
            name for key in COLUMN_LISTS if is_names(step.get(key))
            for name in step[key] if name in names
        ]
        single = [
            step[key] for key in COLUMN_NAMES if step.get(key) in names
        ]
        found += [*used, *single]
        changed = {
            key: [name for name in value if name not in names]
            if key in COLUMN_LISTS and is_names(value) else value
            for key, value in step.items()
        }
        emptied = bool(step.get("columns")) and changed["columns"] == []
        if single or emptied:
            record.lost.append(step_name(step))
            continue
        kept.append(changed)
    cleaned = (kept, list(dict.fromkeys(found)))

    return cleaned


def dropped_columns(recipe: Mapping[str, Any]) -> set[str]:
    """
    レシピの列の削除の手順が落とす列を集める関数

    Parameters
    ----------
    recipe: Mapping[str, Any]
        レシピ

    Returns
    ----------
    names: set[str]
        列の名前
    """
    names = {
        name for step in recipe.get("steps") or []
        if step.get("op") == "drop_columns"
        for name in step.get("columns") or []
    }

    return names


def refused(name: str, fresh: dict[str, Any], reason: str) -> Laid:
    """
    前の問題の手順を引き継がず, 新しい下書きから始めるときの結果を作る関数

    Parameters
    ----------
    name: str
        前の問題の名前
    fresh: dict[str, Any]
        次の問題の下書き
    reason: str
        引き継がない理由の文

    Returns
    ----------
    laid: Laid
        下書きと, 引き継がないことと理由の文
    """
    laid = Laid(deepcopy(fresh), [REFUSED.format(name=name, reason=reason)])

    return laid


def lay_recipe(
    name: str, base: dict[str, Any], mine: dict[str, Any],
    fresh: dict[str, Any], gone: Collection[str]
) -> Laid:
    """
    前の問題で決めた手順を, 次の問題の答えから作った下書きに重ねる関数

    Parameters
    ----------
    name: str
        前の問題の名前 (文に入れる)
    base: dict[str, Any]
        前の問題の答えから作った下書き
    mine: dict[str, Any]
        前の問題で保存したレシピ
    fresh: dict[str, Any]
        次の問題の答えから作った下書き
    gone: Collection[str]
        前の問題のデータにあって, 次の問題のデータに無い列

    Returns
    ----------
    laid: Laid
        重ねたレシピと, 使う人に伝える文. 前の問題で下書きから何も変えて
        いなければ, 下書きのままで文は空
    """
    base, mine, new = tidy(base), tidy(mine), tidy(fresh)
    if mine == base:
        return Laid(deepcopy(fresh), [])
    if new.get("task") != base.get("task"):
        return refused(name, fresh, OTHER_TASK)
    if new.get("target") != base.get("target"):
        return refused(name, fresh, OTHER_TARGET)

    # 手順の並びと, 分割と, 他の設定
    record = Record()
    lists = {
        key: lay_steps(
            base.get(key) or [], mine.get(key) or [], new.get(key) or [],
            record,
        )
        for key in STEP_LISTS if key in mine or key in new
    }
    split, kept, answered = lay_values(
        *(recipe.get("split") or {} for recipe in (base, mine, new))
    )
    record.settings += [SPLIT_NAMES.get(key, OTHER_SETTING) for key in kept]
    record.answered += [
        SPLIT_NAMES.get(key, OTHER_SETTING) for key in answered
    ]
    rest, kept, answered = lay_values(*(
        {
            key: value for key, value in recipe.items()
            if key not in (*STEP_LISTS, "split")
        }
        for recipe in (base, mine, new)
    ))
    record.settings += [SETTING_NAMES.get(key, OTHER_SETTING) for key in kept]
    record.answered += [
        SETTING_NAMES.get(key, OTHER_SETTING) for key in answered
    ]

    # 今のデータに無い列と, 新しい答えで学習に使わなくなった列
    for key in ("column", "time"):
        if split.get(key) in gone:
            split.pop(key)
            if (value := (new.get("split") or {}).get(key)) is not None:
                split[key] = value
    named = [
        name for value in rest.values()
        for name in (value if is_names(value) else [value])
        if isinstance(name, str)
    ]
    if any(name in gone for name in named):
        return refused(name, fresh, UNFIT)
    unused = dropped_columns(new) - dropped_columns(base)
    missing: list[str] = []
    spare: list[str] = []
    for key, steps in lists.items():
        steps, found = without_columns(steps, gone, record, dropping=True)
        missing += found
        lists[key], found = without_columns(
            steps, unused, record, dropping=False
        )
        spare += found
    recipe = {**rest, **lists}
    if split:
        recipe["split"] = split

    laid = Laid(recipe, notes_of(name, record, missing, spare))

    return laid


def notes_of(
    name: str, record: Record, missing: list[str], spare: list[str]
) -> list[str]:
    """
    重ねた結果を, 使う人に伝える文にする関数

    Parameters
    ----------
    name: str
        前の問題の名前
    record: Record
        重ねる間に集めた名前
    missing: list[str]
        今のデータに無いので手順から外した列
    spare: list[str]
        学習に使わなくなったので手順から外した列

    Returns
    ----------
    notes: list[str]
        文の並び (外した手順は, 引き継いだ手順の文に入れない)
    """
    def kept(names: list[str]) -> list[str]:
        return [item for item in names if item not in record.lost]

    lines = [
        (CHANGED, kept(record.changed)), (ADDED, kept(record.added)),
        (REMOVED, record.removed), (SETTINGS, record.settings),
        (ANSWERED, record.answered), (OUTDATED, record.outdated),
        (GONE, missing), (UNUSED, spare),
        (LOST, record.lost),
    ]
    notes = [CARRIED.format(name=name)] + [
        line.format(names="、".join(dict.fromkeys(names)))
        for line, names in lines if names
    ]

    return notes
