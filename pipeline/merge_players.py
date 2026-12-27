"""Join players whom Oracle's Elixir gives two ids, so each person has one page.

The pairs are in merged_players.json. Each one was checked by hand or game by game (see
analysis/find_double_ids.py); nothing is guessed here. Runs after the Leaguepedia games are added and
before series and opponents, so head-to-head and tournaments see the joined player too.
"""
import json

import pandas as pd

import clean
import config

TABLE_FILE = config.ROOT / "pipeline" / "merged_players.json"


def load_table() -> dict:
    return json.loads(TABLE_FILE.read_text(encoding="utf-8"))


def decided_ids(table: dict) -> set[str]:
    """Every id we already made a decision about: merged away, or kept apart on purpose."""
    return set(table["merge"]) | {i for case in table["keep_apart"] for i in case["ids"]}


def _newest_names(players: pd.DataFrame) -> dict[str, str]:
    return players.sort_values(["date", "gameid"], kind="stable").groupby("player_id")["name"].last().to_dict()


def _move_games(players: pd.DataFrame, moves: list[dict]) -> pd.DataFrame:
    """Give single games to the right player, where the source put them under somebody else."""
    names = _newest_names(players)
    for move in moves:
        in_game = players["gameid"] == move["game"]
        ids = set(players.loc[in_game, "player_id"])
        problem = ("the game isn't in the data" if not ids
                   else f"{move['from']} didn't play in it" if move["from"] not in ids
                   else f"{move['to']} is already in it" if move["to"] in ids else "")
        if problem:
            print(f"\n*** NOT MOVED: game {move['game']}, because {problem} (check merged_players.json)")
            continue
        row = in_game & (players["player_id"] == move["from"])
        players.loc[row, "player_id"] = move["to"]
        players.loc[row, "safe_id"] = clean.make_safe_id(move["to"])
        if move["to"] in names:
            players.loc[row, "name"] = names[move["to"]]
    return players


def merge(players: pd.DataFrame, table: dict) -> pd.DataFrame:
    """The same rows, with every second id replaced by the player's main id and the main id's newest name."""
    players = _move_games(players.copy(), table["move_games"])

    games = players.groupby("player_id")["gameid"].agg(set).to_dict()
    names = _newest_names(players)
    accepted: dict[str, str] = {}
    for second, main in table["merge"].items():
        if second not in games:
            continue  # not in the data (any more), e.g. because their year left the site
        shared = games[second] & games.get(main, set())
        if shared:  # nobody plays twice in one game, so these must be two people
            print(f"\n*** NOT MERGED: {second} and {main} both played in {sorted(shared)[0]}, "
                  "so they stay two players (check merged_players.json)")
            continue
        accepted[second] = main
        games[main] = games.get(main, set()) | games[second]  # a third id is checked against both

    rows = players["player_id"].isin(accepted)
    main_ids = players.loc[rows, "player_id"].map(accepted)
    # If the main id itself has no games in the data, the row keeps the name it has
    players.loc[rows, "name"] = main_ids.map(names).fillna(players.loc[rows, "name"])
    players.loc[rows, "player_id"] = main_ids
    players.loc[rows, "safe_id"] = main_ids.map(clean.make_safe_id)
    print(f"Merged {len(accepted)} second ids into their main id ({int(rows.sum())} player rows)")
    return players
