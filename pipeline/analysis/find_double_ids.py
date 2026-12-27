"""Look for people whom Oracle's Elixir gives two ids. Only prints them: it never merges anything itself.

    python pipeline/analysis/find_double_ids.py       (a few minutes; needs the CSVs in data/raw/)

Run it after match_leaguepedia.py, about once a split. leaguepedia_map.json has one id per Leaguepedia
player, so an id of ours that nobody in it points to may be somebody's second id. We ask Leaguepedia who
played in EVERY game of those ids (one row per game, not all ten).
- All games belong to one player we know under another id: a candidate, for you to judge.
- The games belong to several players: the id is two people. Never merge it.

It also lists "name:" ids whose Leaguepedia page was renamed to (or from) another player's page.
To accept a candidate, add it to "merge" in pipeline/merged_players.json.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import leaguepedia` works from anywhere

import leaguepedia
import match_leaguepedia as match
import merge_players

ROWS_PER_QUESTION = 480   # one row per game, so each question fits on one page of 500
TIMES_PER_QUESTION = 130  # a start time can match a few other games too
PAGES_PER_QUESTION = 400
LP_ROLE = {ours: theirs for theirs, ours in leaguepedia.ROLES.items()}
LP_SIDE = {ours: theirs for theirs, ours in leaguepedia.SIDES.items()}
COLUMNS = ["player_id", "gameid", "date", "lp_player"]


# ---- the questions ----

def quoted(names: list[str]) -> str:
    return ",".join("'" + name.replace("\\", "\\\\").replace("'", "\\'") + "'" for name in names)


def role_and_side(position: str, side: str) -> str:
    return f"SP.Role='{LP_ROLE[position]}' AND SP.Side='{LP_SIDE[side]}'"


def where_ids(rows: pd.DataFrame) -> str:
    """Exactly these rows, by Riot game id + role + side."""
    parts = [f"({role_and_side(*spot)} AND SG.RiotPlatformGameId IN ({quoted(list(group['gameid']))}))"
             for spot, group in rows.groupby(["position", "side"])]
    return " OR ".join(parts)


def where_times(rows: pd.DataFrame) -> str:
    """For games without a Riot id: the same role and side in any game that started around then."""
    return " OR ".join(f"({role_and_side(r.position, r.side)} AND {match.around(r.date)})" for r in rows.itertuples())


def ask(rows: pd.DataFrame, size: int, where) -> pd.DataFrame:
    answers: list[dict] = []
    for start in range(0, len(rows), size):
        print(f"Asking about player rows {start + 1} to {min(start + size, len(rows))} of {len(rows)}", flush=True)
        answers += leaguepedia.query(match.TABLES, match.FIELDS, where(rows.iloc[start:start + size]), match.ORDER,
                                     join_on=match.JOIN, post=True)
        time.sleep(leaguepedia.PAUSE_SECONDS)
    return match.tidy(answers)


# ---- who played those games? ----

def second_ids(players: pd.DataFrame, table: dict) -> pd.DataFrame:
    """All rows of the ids that no Leaguepedia player points to."""
    return players[~players["player_id"].isin(set(table["players"].values()))]


def pair_one_row(rows: pd.DataFrame, lp: pd.DataFrame) -> pd.DataFrame:
    """Without a shared id: same role, side, champion and K/D/A, starting within 5 minutes."""
    pairs = rows.merge(lp, on=match.SCOREBOARD)
    gap = (pd.to_datetime(pairs["date"]) - pd.to_datetime(pairs["lp_date"])).abs()
    return pairs[gap <= match.START_WINDOW]


def who_played(rows: pd.DataFrame) -> pd.DataFrame:
    """Leaguepedia's player for each of our rows (rows it doesn't have are missing from the answer)."""
    has_riot_id = rows["gameid"].str.match(match.RIOT_ID)
    with_id, without_id = rows[has_riot_id], rows[~has_riot_id]
    found = [pd.DataFrame(columns=COLUMNS)]
    if len(with_id):
        found.append(match.pair_by_id(with_id, ask(with_id, ROWS_PER_QUESTION, where_ids))[COLUMNS])
    if len(without_id):
        found.append(pair_one_row(without_id, ask(without_id, TIMES_PER_QUESTION, where_times))[COLUMNS])
    return pd.concat(found, ignore_index=True)


def judge(rows: pd.DataFrame, found: pd.DataFrame, players: pd.DataFrame, table: dict) -> dict[str, list[dict]]:
    """Sort the ids into: one (a candidate), several (two people), same_game (never the same person), unclear."""
    games = players.groupby("player_id")["gameid"].agg(set)
    result: dict[str, list[dict]] = {"one": [], "several": [], "same_game": [], "unclear": []}
    for second, group in rows.groupby("player_id"):
        pages = found.loc[found["player_id"] == second, "lp_player"]
        case = {"second": second, "games": len(group), "checked": len(pages), "pages": pages.value_counts().to_dict()}
        mains = {table["players"].get(page) for page in case["pages"]}
        if len(mains) == 1 and None not in mains:
            case["main"] = mains.pop()
            shared = games[second] & games.get(case["main"], set())
            result["same_game" if shared else "one"].append(case)
        else:
            result["several" if len(mains) > 1 else "unclear"].append(case)
    return result


# ---- renamed pages ----

def renamed(table: dict, redirects: list[dict]) -> list[dict]:
    """"name:" ids whose page is another name for the page of a player with a different id.

    `redirects` has one row per old or other name of a page. All names of one page are one group.
    """
    known = table["players"]
    groups: dict[str, set[str]] = {}
    for row in redirects:
        groups.setdefault(row["page"], {row["page"]}).add(row["name"])
    result = []
    for page, page_names in sorted(groups.items()):
        ids = {known[name]: name for name in sorted(page_names) if name in known}
        real = sorted(i for i in ids if not i.startswith("name:"))
        name_only = sorted(i for i in ids if i.startswith("name:"))
        main = (real or name_only or [None])[0]
        for second in name_only:
            if second != main:
                result.append({"second": second, "main": main,
                               "why": f"Leaguepedia pages {ids[second]!r} and {ids[main]!r} are both {page!r} now"})
    return result


def ask_redirects(table: dict) -> list[dict]:
    """Every name of the pages that "name:" ids point to: first where the pages went, then all names of those."""
    def ask_about(column: str, names: list[str]) -> list[dict]:
        rows: list[dict] = []
        for part in match.chunks(names, PAGES_PER_QUESTION):
            print(f"Asking about {len(part)} page names", flush=True)
            rows += leaguepedia.query("PlayerRedirects=PR", "PR.AllName=name,PR.OverviewPage=page",
                                      f"PR.{column} IN ({quoted(part)})", "PR.OverviewPage,PR.AllName", post=True)
            time.sleep(leaguepedia.PAUSE_SECONDS)
        return rows

    pages = {page for page, player_id in table["players"].items() if player_id.startswith("name:")}
    now = {row["page"] for row in ask_about("AllName", sorted(pages))}
    return ask_about("OverviewPage", sorted(pages | now))


# ---- the report ----

def describe(players: pd.DataFrame, player_id: str) -> str:
    rows = players[players["player_id"] == player_id].sort_values("date")
    if rows.empty:
        return f"{player_id} (not in the data)"
    return (f"{player_id} \"{rows['name'].iloc[-1]}\", {len(rows)} games, {', '.join(rows['team'].unique()[-3:])}, "
            f"{rows['date'].iloc[0][:10]} to {rows['date'].iloc[-1][:10]}")


def report(players: pd.DataFrame, result: dict[str, list[dict]], renames: list[dict], decided: set[str]) -> None:
    def show(title: str, cases: list[dict]) -> None:
        cases = [case for case in cases if case["second"] not in decided]
        print(f"\n{title}: {len(cases)}")
        for case in cases:
            print("  " + describe(players, case["second"]))
            if "main" in case:
                print("    = " + describe(players, case["main"]))
            print("    " + case.get("why", f"{case.get('checked')} of {case.get('games')} games checked: {case.get('pages')}"))

    print(f"\n{len(decided)} ids are already decided in {merge_players.TABLE_FILE.name} and not listed again")
    show("Candidates (every game we could check belongs to one player with another id)", result["one"])
    show("Renamed pages (look at these first, a name can be reused)", renames)
    show("TWO PEOPLE under one id, never merge", result["several"])
    show("In the same game as the other id, so not the same person", result["same_game"])
    show("Unclear (Leaguepedia doesn't have the games, or we don't know the player)", result["unclear"])


def find(players: pd.DataFrame, table: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    rows = second_ids(players, table)
    print(f"{rows['player_id'].nunique()} ids that no Leaguepedia player points to, {len(rows)} player rows", flush=True)
    return judge(rows, who_played(rows), players, table), renamed(table, ask_redirects(table))


def main() -> None:
    players = match.load_players()
    table = json.loads(match.MAP_FILE.read_text(encoding="utf-8"))
    result, renames = find(players, table)
    report(players, result, renames, merge_players.decided_ids(merge_players.load_table()))


if __name__ == "__main__":
    main()
