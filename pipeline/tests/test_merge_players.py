"""Tests for joining players with two ids. Made-up data, no network."""
import sys
from pathlib import Path

import pandas as pd
import pytest

PIPELINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PIPELINE), str(PIPELINE / "analysis")]

import clean
import find_double_ids
import match_leaguepedia
import merge_players


def rows(game: str, date: str, blue: tuple[str, str], red: tuple[str, str]) -> list[dict]:
    """The two mid laners of one game, as (id, name)."""
    return [{"gameid": game, "date": date, "side": side, "position": "mid", "player_id": player_id,
             "safe_id": clean.make_safe_id(player_id), "name": name, "team": f"Team {side}", "champion": f"{side} champ",
             "kills": 5, "deaths": 2, "assists": 3, "cs": 200}
            for side, (player_id, name) in [("Blue", blue), ("Red", red)]]


OLD, MAIN, RIVAL = ("name:NM ace", "NM ace"), ("oe:1", "Ace"), ("oe:9", "Rival")


@pytest.fixture
def players() -> pd.DataFrame:
    """Ace has two games as "NM ace" (one of them the newest) and two under the real id, with a new name since."""
    return pd.DataFrame(rows("G1", "2026-01-01", OLD, RIVAL) + rows("G2", "2026-01-02", MAIN, RIVAL)
                        + rows("G3", "2026-01-03", ("oe:1", "Ace2"), RIVAL) + rows("G4", "2026-01-04", OLD, RIVAL))


def table(merge: dict | None = None, moves: list[tuple[str, str, str]] = ()) -> dict:
    return {"merge": merge or {}, "keep_apart": [],
            "move_games": [{"game": g, "from": a, "to": b} for g, a, b in moves]}


# ---- merging ----

def test_both_ids_become_one_player(players):
    out = merge_players.merge(players, table({"name:NM ace": "oe:1"}))
    assert len(out) == len(players)
    ace = out[out["player_id"] == "oe:1"]
    assert list(ace["gameid"]) == ["G1", "G2", "G3", "G4"]
    assert set(ace["safe_id"]) == {"oe_1"}
    assert "name:NM ace" not in set(out["player_id"])


def test_the_name_comes_from_the_main_id(players):
    out = merge_players.merge(players, table({"name:NM ace": "oe:1"}))
    newest = out[out["player_id"] == "oe:1"].sort_values("date").iloc[-1]
    assert newest["name"] == "Ace2"  # not "NM ace", although that id has the newest game


def test_the_opponent_sees_the_main_id_too(players):
    out = clean.attach_opponents(merge_players.merge(players, table({"name:NM ace": "oe:1"})))
    assert set(out.loc[out["player_id"] == "oe:9", "opp_player_id"]) == {"oe:1"}


def test_two_ids_in_one_game_stay_two_players(players, capsys):
    out = merge_players.merge(players, table({"oe:9": "oe:1", "name:NM ace": "oe:1"}))
    assert set(out["player_id"]) == {"oe:9", "oe:1"}  # the other pair is still merged
    assert "NOT MERGED: oe:9 and oe:1" in capsys.readouterr().out


def test_two_second_ids_in_one_game_are_not_both_merged(capsys):
    both = pd.DataFrame(rows("G1", "2026-01-01", ("name:A", "A"), ("name:B", "B"))
                        + rows("G2", "2026-01-02", MAIN, RIVAL))
    out = merge_players.merge(both, table({"name:A": "oe:1", "name:B": "oe:1"}))
    assert set(out["player_id"]) == {"oe:1", "name:B", "oe:9"}
    assert "NOT MERGED: name:B" in capsys.readouterr().out


def test_an_id_that_left_the_data_is_ignored(players):
    out = merge_players.merge(players, table({"oe:gone": "oe:1"}))
    pd.testing.assert_frame_equal(out, players)


def test_a_main_id_that_left_the_data_still_gives_one_page():
    left = pd.DataFrame(rows("G1", "2026-01-01", OLD, RIVAL))
    out = merge_players.merge(left, table({"name:NM ace": "oe:1"}))
    assert (out.iloc[0]["player_id"], out.iloc[0]["name"]) == ("oe:1", "NM ace")


# ---- moving single games ----

def test_a_moved_game_changes_only_that_row(players):
    other = pd.concat([players, pd.DataFrame(rows("G5", "2026-01-05", ("oe:2", "Bee"), RIVAL))], ignore_index=True)
    out = merge_players.merge(other, table(moves=[("G2", "oe:1", "oe:2")]))
    changed = (out != other).any(axis=1)
    assert list(other.index[changed]) == [2]  # G2, blue side
    row = out.loc[2]
    assert (row["player_id"], row["safe_id"], row["name"]) == ("oe:2", "oe_2", "Bee")
    same = ["gameid", "date", "side", "position", "team", "champion", "kills", "deaths", "assists", "cs"]
    assert row[same].equals(other.loc[2, same])
    seen = clean.attach_opponents(out)
    rival = seen[(seen["player_id"] == "oe:9") & (seen["gameid"] == "G2")].iloc[0]
    assert (rival["opp_player_id"], rival["opp_name"]) == ("oe:2", "Bee")


@pytest.mark.parametrize("move, why", [
    (("G99", "oe:1", "oe:2"), "the game isn't in the data"),
    (("G1", "oe:1", "oe:2"), "oe:1 didn't play in it"),
    (("G2", "oe:1", "oe:9"), "oe:9 is already in it"),
])
def test_a_wrong_move_is_skipped_loudly_and_the_rest_goes_on(players, capsys, move, why):
    out = merge_players.merge(players, table({"name:NM ace": "oe:1"}, [move, ("G3", "oe:1", "oe:2")]))
    printed = capsys.readouterr().out
    assert printed.count("NOT MOVED") == 1 and why in printed
    ids = out[out["side"] == "Blue"].set_index("gameid")["player_id"].to_dict()
    assert ids == {"G1": "oe:1", "G2": "oe:1", "G3": "oe:2", "G4": "oe:1"}


# ---- the real table ----

def test_no_id_is_both_a_second_and_a_main_id():
    merge = merge_players.load_table()["merge"]
    assert not set(merge) & set(merge.values())


def test_people_kept_apart_are_not_merged():
    real = merge_players.load_table()
    for case in real["keep_apart"]:
        assert case["reason"]
        assert len({real["merge"].get(i, i) for i in case["ids"]}) == len(case["ids"])
    assert "name:HM CKZ1" not in real["merge"]


# ---- finding new candidates (analysis/find_double_ids.py) ----

NAMES = {"players": {"Ace (Page)": "oe:1", "Rival (Page)": "oe:9"}}


def judge(players: pd.DataFrame, pages: list[tuple[str, str]]) -> dict[str, list[dict]]:
    found = pd.DataFrame([{"player_id": "name:NM ace", "gameid": g, "lp_player": p} for g, p in pages],
                         columns=["player_id", "gameid", "lp_player"])
    return find_double_ids.judge(find_double_ids.second_ids(players, NAMES), found, players, NAMES)


@pytest.mark.parametrize("pages, kind", [
    ([("G1", "Ace (Page)"), ("G4", "Ace (Page)")], "one"),
    ([("G1", "Ace (Page)"), ("G4", "Rival (Page)")], "several"),   # two people used the same name
    ([("G1", "Ace (Page)"), ("G4", "Somebody new")], "several"),
    ([("G1", "Rival (Page)"), ("G4", "Rival (Page)")], "same_game"),
    ([], "unclear"),
])
def test_second_ids_are_judged_on_all_their_games(players, pages, kind):
    result = judge(players, pages)
    assert {k: len(cases) for k, cases in result.items() if cases} == {kind: 1}
    assert result[kind][0]["second"] == "name:NM ace"


def test_one_row_is_paired_by_scoreboard_and_start_time(players):
    mine = players[players["gameid"] == "G1"].assign(date="2026-01-01 10:00:00").iloc[:1]
    theirs = mine[match_leaguepedia.SCOREBOARD].assign(lp_date="2026-01-01 10:03:00", lp_player="Ace (Page)")
    assert len(find_double_ids.pair_one_row(mine, theirs)) == 1
    assert find_double_ids.pair_one_row(mine, theirs.assign(lp_date="2026-01-01 10:09:00")).empty
    assert find_double_ids.pair_one_row(mine, theirs.assign(kills=6)).empty


def test_renamed_pages_are_listed_also_through_a_third_name():
    known = {"players": {"Old": "name:X Old", "New": "oe:1", "Older": "name:Y Older", "Alone": "name:Z"}}
    redirects = [{"name": "Old", "page": "New"}, {"name": "New", "page": "New"}, {"name": "Alone", "page": "Alone"}]
    assert [(c["second"], c["main"]) for c in find_double_ids.renamed(known, redirects)] == [("name:X Old", "oe:1")]
    through_a_third = [{"name": "Older", "page": "Newest"}, {"name": "New", "page": "Newest"}]
    assert [(c["second"], c["main"]) for c in find_double_ids.renamed(known, through_a_third)] == [("name:Y Older", "oe:1")]


def test_names_with_quotes_are_safe_in_a_question():
    assert find_double_ids.quoted(["O'Neil", "Bob"]) == "'O\\'Neil','Bob'"
