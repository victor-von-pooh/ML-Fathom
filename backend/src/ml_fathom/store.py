import json
import re
import threading
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

# 登録したデータの一覧のファイル
SOURCES_FILE = "sources.json"

# 書き出し先ごとの問題の答えのバージョンのファイル
ANSWERS_FILE = "answer_versions.json"

# 前の問題で決めた手順のうち, 次の問題の始まりに使うもののファイル
CARRIED_FILE = "carried.yaml"

# 書き出したときに残す目印の項目 (データセットに効く答えのバージョン, 問題に
# 入れたデータ, 保存したレシピのバージョン, 書き出したファイルの大きさと
# 更新時刻, 始めたデータの読み方のバージョン, 書き出したデータの ID)
ANSWER_MARKS = (
    "dataset_answer_version", "data_source", "recipe_version",
    "dataset_stamp", "load_version", "source_id",
)

# 書き出すデータセットの名前に使える文字
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


class SourceStore:
    def __init__(self, home: Path):
        # 保存場所を保存
        self.home = home
        self.lock = threading.Lock()
        # 書き出し先のパスごとに, 書けなかった目印を, ファイルに書けるまで
        # 持つ. 読む側はロック無しで読み, 書く側はファイルを replace した
        # 後に clear する順序に頼る (読む側が目印を見失わないため)
        self.kept_answers: dict[str, dict[str, Optional[str]]] = {}

    @property
    def sources_path(self) -> Path:
        """
        登録したデータの一覧のファイルの場所を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        path: Path
            sources.json の場所
        """
        path = self.home / SOURCES_FILE

        return path

    def read(self) -> list[dict[str, Any]]:
        """
        登録したデータの一覧を読む関数

        Parameters
        ----------
        None

        Returns
        ----------
        sources: list[dict[str, Any]]
            登録したデータ (無い, 壊れている場合は空)
        """
        # 無いファイルは空. 壊れたファイルは, 次の書き込みで上書きして
        # 登録を失わないように .bak に退避してから空として扱う
        try:
            loaded = json.loads(self.sources_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            backup = self.sources_path.with_suffix(".bak")
            try:
                self.sources_path.replace(backup)
            except OSError:
                pass
            return []
        if not isinstance(loaded, list):
            return []
        sources = [item for item in loaded if isinstance(item, dict)]

        return sources

    def write(self, sources: list[dict[str, Any]]) -> None:
        """
        登録したデータの一覧を書く関数

        Parameters
        ----------
        sources: list[dict[str, Any]]
            登録したデータ

        Returns
        ----------
        None
        """
        # 書きかけを読まないように一時ファイルから置き換え
        self.home.mkdir(parents=True, exist_ok=True)
        temporary = self.sources_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(sources, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temporary.replace(self.sources_path)

    def get(self, source_id: str) -> Optional[dict[str, Any]]:
        """
        1 つの登録したデータを返す関数

        Parameters
        ----------
        source_id: str
            データの ID

        Returns
        ----------
        source: Optional[dict[str, Any]]
            登録したデータ, 無ければ None
        """
        # ID で探す
        source = next(
            (item for item in self.read() if item.get("id") == source_id),
            None
        )

        return source

    def add(
        self, path: Path, name: str, loader: str, kind: str,
        options: dict[str, Any]
    ) -> dict[str, Any]:
        """
        データを登録する関数

        Parameters
        ----------
        path: Path
            ファイルかディレクトリ
        name: str
            表示の名前
        loader: str
            読み込みの名前
        kind: str
            データの種類
        options: dict[str, Any]
            読み込みの設定

        Returns
        ----------
        source: dict[str, Any]
            登録したデータ
        """
        # 短い ID を付けて先頭に加える
        source = {
            "id": uuid.uuid4().hex[:10],
            "name": name,
            "path": str(path),
            "loader": loader,
            "kind": kind,
            "options": options,
            "target": None,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self.lock:
            sources = self.read()
            sources.insert(0, source)
            self.write(sources)

        return source

    def update(
        self, source_id: str, changes: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """
        登録したデータの名前, 目的の列, 読み込みの設定, 始めた問題の設定と
        その通知と読み方と下書き, プロジェクトへ書き出した場所, 決めてほしい
        ことの残りを変える関数

        Parameters
        ----------
        source_id: str
            データの ID
        changes: dict[str, Any]
            変える項目と値

        Returns
        ----------
        source: Optional[dict[str, Any]]
            変えた後のデータ, 無ければ None
        """
        # 決まった項目だけを書き換える
        allowed = {
            "name", "target", "loader", "options", "kind", "problem",
            "problem_part", "problem_created", "problem_notes",
            "problem_load", "problem_draft", "problem_carried",
            "project_dataset", "undecided", "exported_undecided",
        }
        with self.lock:
            sources = self.read()
            for item in sources:
                if item.get("id") == source_id:
                    item.update(
                        {k: v for k, v in changes.items() if k in allowed}
                    )
                    self.write(sources)
                    return item

        return None

    def fill(
        self, source_id: str, key: str, value: Any
    ) -> tuple[Optional[dict[str, Any]], bool]:
        """
        登録したデータの項目が空のときだけ値を書く関数

        確認と書き込みを同じロックの中で行う (同時に 2 回送っても, 先に
        書いた値を上書きしないため)

        Parameters
        ----------
        source_id: str
            データの ID
        key: str
            書く項目
        value: Any
            書く値

        Returns
        ----------
        filled: tuple[Optional[dict[str, Any]], bool]
            データ (無ければ None) と, 書いたか (既に値があれば False)
        """
        # 値のある項目は替えない
        with self.lock:
            sources = self.read()
            for item in sources:
                if item.get("id") == source_id:
                    if item.get(key) is not None:
                        return item, False
                    item[key] = value
                    self.write(sources)
                    return item, True
        filled: tuple[Optional[dict[str, Any]], bool] = (None, False)

        return filled

    def remove(self, source_id: str) -> bool:
        """
        データの登録を外す関数 (元のファイルは消さない)

        Parameters
        ----------
        source_id: str
            データの ID

        Returns
        ----------
        removed: bool
            外したか
        """
        # 一覧から除き, 保存したレシピも消す
        with self.lock:
            sources = self.read()
            kept = [item for item in sources if item.get("id") != source_id]
            if len(kept) == len(sources):
                return False
            self.write(kept)
        self.remove_recipe(source_id)
        removed = True

        return removed

    def owned(
        self, belongs: Callable[[str], bool], remove: bool = False
    ) -> tuple[int, int, int]:
        """
        1 つの問題につながる登録したデータ, レシピ, 書き出したときの目印を
        数え, 求められれば消す関数 (元のファイルと書き出したデータセットは
        消さない)

        Parameters
        ----------
        belongs: Callable[[str], bool]
            記録した問題の場所 (problem) が, その問題を指すか
        remove: bool = False
            消すか (False なら数えるだけ)

        Returns
        ----------
        counts: tuple[int, int, int]
            登録したデータ, 保存したレシピ, 書き出したときの目印の数 (消した
            場合は消した数)

        Raises
        ----------
        OSError
            一覧か目印のファイルを書けない場合と, 目印のファイルがあるのに
            読めない場合
        """
        # 一覧と目印を同じロックの中で 1 回ずつ読み書きする (間に別の要求が
        # 挟まって, 消した行をその要求が書き戻さないように)
        with self.lock:
            sources = self.read()
            linked = [
                str(item.get("id")) for item in sources
                if isinstance(item.get("problem"), str)
                and belongs(item["problem"])
            ]
            recipes = [
                source_id for source_id in linked
                if self.recipe_path(source_id).is_file()
            ]
            # 消すときは, 壊れた目印のファイルを .bak に退避して空として扱う
            answers = self.read_answers(repair=remove)
            marks = {
                key for key, item in (answers | self.kept_answers).items()
                if isinstance(item.get("problem"), str)
                and belongs(str(item["problem"]))
            }
            if remove:
                if linked:
                    self.write([
                        item for item in sources
                        if str(item.get("id")) not in linked
                    ])
                if marks:
                    self.write_answers({
                        key: item for key, item in answers.items()
                        if key not in marks
                    })
                    for key in marks:
                        self.kept_answers.pop(key, None)
                for source_id in recipes:
                    self.recipe_path(source_id).unlink(missing_ok=True)
                self.write_carried([
                    item for item in self.read_carried()
                    if not belongs(item["problem"])
                ])
        counts = (len(linked), len(recipes), len(marks))

        return counts

    def write_answers(
        self, answers: dict[str, dict[str, Optional[str]]]
    ) -> None:
        """
        書き出し先ごとの目印の全体を書く関数 (ロックは呼ぶ側が持つ)

        Parameters
        ----------
        answers: dict[str, dict[str, Optional[str]]]
            書き出し先のパスから目印への辞書

        Returns
        ----------
        None
        """
        # 書きかけを読まないように一時ファイルから置き換え
        self.home.mkdir(parents=True, exist_ok=True)
        temporary = self.answers_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(answers, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temporary.replace(self.answers_path)

    def recipe_path(self, source_id: str) -> Path:
        """
        データごとのレシピのファイルの場所を返す関数

        Parameters
        ----------
        source_id: str
            データの ID

        Returns
        ----------
        path: Path
            レシピの YAML の場所
        """
        path = self.home / "recipes" / f"{source_id}.yaml"

        return path

    def read_recipe(self, source_id: str) -> Optional[dict[str, Any]]:
        """
        保存したレシピを読む関数

        Parameters
        ----------
        source_id: str
            データの ID

        Returns
        ----------
        recipe: Optional[dict[str, Any]]
            レシピ, 無ければ None
        """
        # 無いか壊れている場合は None
        try:
            loaded = yaml.safe_load(
                self.recipe_path(source_id).read_text(encoding="utf-8")
            )
        except (OSError, yaml.YAMLError):
            return None
        recipe = loaded if isinstance(loaded, dict) else None

        return recipe

    def write_recipe(self, source_id: str, recipe: dict[str, Any]) -> None:
        """
        レシピを保存する関数

        Parameters
        ----------
        source_id: str
            データの ID
        recipe: dict[str, Any]
            レシピ

        Returns
        ----------
        None
        """
        # データごとの YAML に, 一時ファイルから置き換えて保存
        path = self.recipe_path(source_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with self.lock:
            temporary.write_text(
                yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False),
                encoding="utf-8"
            )
            temporary.replace(path)

    def remove_recipe(self, source_id: str) -> None:
        """
        保存したレシピを消す関数 (無ければ何もしない)

        Parameters
        ----------
        source_id: str
            データの ID

        Returns
        ----------
        None
        """
        self.recipe_path(source_id).unlink(missing_ok=True)

    def read_carried(self) -> list[dict[str, Any]]:
        """
        次の問題の始まりに使う手順の記録を読む関数

        Parameters
        ----------
        None

        Returns
        ----------
        records: list[dict[str, Any]]
            keep_carried で残した記録 (無いか壊れている場合は空)
        """
        try:
            loaded = yaml.safe_load(
                (self.home / CARRIED_FILE).read_text(encoding="utf-8")
            )
        except (OSError, ValueError, yaml.YAMLError):
            return []
        records = [
            item for item in loaded if isinstance(item, dict)
            and isinstance(item.get("problem"), str)
        ] if isinstance(loaded, list) else []

        return records

    def write_carried(self, records: list[dict[str, Any]]) -> None:
        """
        次の問題の始まりに使う手順の記録の全体を書く関数 (ロックは呼ぶ側が
        持つ)

        Parameters
        ----------
        records: list[dict[str, Any]]
            記録の並び (空ならファイルを消す)

        Returns
        ----------
        None
        """
        path = self.home / CARRIED_FILE
        if not records:
            path.unlink(missing_ok=True)
            return
        self.home.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            yaml.safe_dump(records, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
        temporary.replace(path)

    def keep_carried(
        self, problem: str, records: list[dict[str, Any]]
    ) -> None:
        """
        1 つの問題の始まりに使う手順の記録を, 前の記録と入れ替える関数

        同じ問題に 2 回頼まれても, 記録は増えない. 作りかけで消した問題の記録も
        ここで片付ける

        Parameters
        ----------
        problem: str
            次の問題の problem.yaml の絶対パス
        records: list[dict[str, Any]]
            段ごとの記録. problem (同じパス), created (次の問題を作った時刻),
            part (段の名前. 段が 1 つなら None), name (前の問題の名前),
            draft (前の問題の下書き), recipe (前の問題で保存したレシピ),
            columns (前の問題のデータの列)

        Returns
        ----------
        None
        """
        with self.lock:
            others = [
                item for item in self.read_carried()
                if item["problem"] != problem
                and Path(item["problem"]).is_file()
            ]
            self.write_carried([*others, *records])

    @property
    def answers_path(self) -> Path:
        """
        書き出し先ごとの問題の答えのバージョンのファイルの場所を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        path: Path
            answer_versions.json の場所
        """
        path = self.home / ANSWERS_FILE

        return path

    @staticmethod
    def back_up(path: Path) -> None:
        """
        壊れたファイルを .bak に退避する関数

        Parameters
        ----------
        path: Path
            壊れたファイル

        Returns
        ----------
        None
        """
        try:
            path.replace(path.with_suffix(".bak"))
        except OSError:
            pass

    def read_answers(
        self, repair: bool = True
    ) -> dict[str, dict[str, Optional[str]]]:
        """
        書き出し先ごとの問題の場所と, 書き出したときの目印を読む関数

        Parameters
        ----------
        repair: bool = True
            壊れたファイルを .bak に退避するか (読むだけの処理は False で,
            空として扱う)

        Returns
        ----------
        answers: dict[str, dict[str, Optional[str]]]
            書き出し先のパスから, problem (問題の場所), dataset_answer_version
            (データセットに効く答えのバージョン), data_source (問題に入れた
            データ), recipe_version (保存したレシピのバージョン),
            dataset_stamp (書き出したファイルの大きさと更新時刻),
            load_version (始めたデータの読み込みと読み込みの設定の
            バージョン), source_id (書き出した登録したデータの ID) の記録へ.
            バージョンを求められなかった記録と, 答えの全体のバージョンだけを
            持つ前の形の記録では, dataset_answer_version が None. レシピを
            使わない書き出しと前の形の記録では, recipe_version が None.
            書き出し先がファイル 1 つでない書き出しと前の形の記録では,
            dataset_stamp が None. レシピを使わない書き出しと前の形の記録では,
            load_version と source_id が None (無い, 壊れている, 形の違う
            項目は含めない)

        Raises
        ----------
        OSError
            ファイルがあるのに読めない場合 (他の記録を消さないため)
        """
        # 古い保存場所にはファイルが無いので空. 壊れたファイルは, 次の書き込み
        # で他の書き出し先の記録を失わないように .bak に退避して空として
        # 扱う. 読めないだけの場合 (権限など) は上書きしないよう例外にする
        try:
            loaded = json.loads(self.answers_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError:
            if repair:
                self.back_up(self.answers_path)
            return {}
        if not isinstance(loaded, dict):
            if repair:
                self.back_up(self.answers_path)
            return {}
        answers: dict[str, dict[str, Optional[str]]] = {}
        for key, item in loaded.items():
            if not isinstance(item, dict) or not isinstance(
                item.get("problem"), str
            ):
                continue
            values = [item.get(name) for name in ANSWER_MARKS]
            if all(isinstance(value, (str, type(None))) for value in values):
                answers[key] = {"problem": item["problem"]} | dict(
                    zip(ANSWER_MARKS, values, strict=True)
                )

        return answers

    def get_answer(
        self, dataset: str, repair: bool = True
    ) -> Optional[dict[str, Optional[str]]]:
        """
        書き出し先の問題の場所と, 書き出したときの目印を返す関数

        Parameters
        ----------
        dataset: str
            書き出し先のパス (project.dataset の記録のまま)
        repair: bool = True
            壊れたファイルを .bak に退避するか (read_answers と同じ)

        Returns
        ----------
        answer: Optional[dict[str, Optional[str]]]
            problem, dataset_answer_version, data_source, recipe_version,
            dataset_stamp, load_version, source_id の記録. 残していなければ全体で None. 値の意味は
            read_answers と同じ. ファイルに書けずにアプリの中に持つ目印が
            あれば, ファイルより先に返す

        Raises
        ----------
        OSError
            ファイルがあるのに読めず, アプリの中にも目印が無い場合
        """
        # ファイルに書けなかった目印の方が新しい
        kept = self.kept_answers.get(dataset)
        if kept is not None:
            return dict(kept)
        answer = self.read_answers(repair).get(dataset)

        return answer

    def write_answer(
        self, dataset: str, problem: str, version: Optional[str],
        source: Optional[str], recipe: Optional[str] = None,
        stamp: Optional[str] = None, load: Optional[str] = None,
        source_id: Optional[str] = None
    ) -> bool:
        """
        書き出し先の問題の場所と, 書き出したときの目印を残す関数

        Parameters
        ----------
        dataset: str
            書き出し先のパス (project.dataset の記録のまま)
        problem: str
            問題の設定 (problem.yaml) の場所
        version: Optional[str]
            データセットに効く答えのバージョン (求められなければ None. この
            段階で書き出したことは残すため, バージョンを None にして記録する)
        source: Optional[str]
            問題に入れたデータ (data.source. 入れていなければ None)
        recipe: Optional[str] = None
            保存したレシピのバージョン (レシピを使わない書き出しは None)
        stamp: Optional[str] = None
            書き出したファイルの大きさと更新時刻 (書き出し先がファイル 1 つで
            ない書き出しは None)
        load: Optional[str] = None
            始めたデータの読み込みと読み込みの設定のバージョン (レシピを
            使わない書き出しは None)
        source_id: Optional[str] = None
            書き出した登録したデータの ID (レシピと読み方を比べる相手.
            レシピを使わない書き出しは None)

        Returns
        ----------
        written: bool
            バージョンを残したか

        Raises
        ----------
        OSError
            ファイルを読めないか書けない場合 (目印はアプリの中に持つので,
            進捗はこの書き出しを済みと数える)
        """
        # 書きかけを読まないように一時ファイルから置き換え. 前の形の記録も
        # 新しい形で書き直す. 前に書けなかった目印も一緒に書く
        entry: dict[str, Optional[str]] = {
            "problem": problem, "dataset_answer_version": version,
            "data_source": source, "recipe_version": recipe,
            "dataset_stamp": stamp, "load_version": load,
            "source_id": source_id,
        }
        with self.lock:
            self.kept_answers[dataset] = entry
            answers = self.read_answers() | self.kept_answers
            self.home.mkdir(parents=True, exist_ok=True)
            temporary = self.answers_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(answers, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            temporary.replace(self.answers_path)
            self.kept_answers.clear()

        return version is not None

    def dataset_dir(self, name: str) -> Path:
        """
        書き出すデータセットの既定の場所を返す関数

        Parameters
        ----------
        name: str
            データセットの名前

        Returns
        ----------
        path: Path
            保存場所の datasets の下

        Raises
        ----------
        ValueError
            名前に使えない文字がある場合
        """
        # 名前を確かめてから場所を作る
        if not NAME_PATTERN.fullmatch(name):
            raise ValueError(
                "データセットの名前は英数字か「_」「-」「.」 (64 文字まで) にして"
                "ください。"
            )
        path = self.home / "datasets" / name

        return path
