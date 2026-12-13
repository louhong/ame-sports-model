"""Team name normalisation (NBA, NFL). Every source names teams differently."""
from __future__ import annotations

NBA_TEAMS: dict[str, tuple[str, str]] = {
    # abbr: (full name, nickname)
    "ATL": ("Atlanta Hawks", "Hawks"), "BOS": ("Boston Celtics", "Celtics"),
    "BKN": ("Brooklyn Nets", "Nets"), "CHA": ("Charlotte Hornets", "Hornets"),
    "CHI": ("Chicago Bulls", "Bulls"), "CLE": ("Cleveland Cavaliers", "Cavaliers"),
    "DAL": ("Dallas Mavericks", "Mavericks"), "DEN": ("Denver Nuggets", "Nuggets"),
    "DET": ("Detroit Pistons", "Pistons"), "GSW": ("Golden State Warriors", "Warriors"),
    "HOU": ("Houston Rockets", "Rockets"), "IND": ("Indiana Pacers", "Pacers"),
    "LAC": ("LA Clippers", "Clippers"), "LAL": ("Los Angeles Lakers", "Lakers"),
    "MEM": ("Memphis Grizzlies", "Grizzlies"), "MIA": ("Miami Heat", "Heat"),
    "MIL": ("Milwaukee Bucks", "Bucks"), "MIN": ("Minnesota Timberwolves", "Timberwolves"),
    "NOP": ("New Orleans Pelicans", "Pelicans"), "NYK": ("New York Knicks", "Knicks"),
    "OKC": ("Oklahoma City Thunder", "Thunder"), "ORL": ("Orlando Magic", "Magic"),
    "PHI": ("Philadelphia 76ers", "76ers"), "PHX": ("Phoenix Suns", "Suns"),
    "POR": ("Portland Trail Blazers", "Trail Blazers"), "SAC": ("Sacramento Kings", "Kings"),
    "SAS": ("San Antonio Spurs", "Spurs"), "TOR": ("Toronto Raptors", "Raptors"),
    "UTA": ("Utah Jazz", "Jazz"), "WAS": ("Washington Wizards", "Wizards"),
}

_ALIASES = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS",
    "PHO": "PHX", "BRK": "BKN", "CHO": "CHA", "LOS ANGELES CLIPPERS": "LAC", "SIXERS": "PHI",
    "BLAZERS": "POR", "CAVS": "CLE", "MAVS": "DAL", "WOLVES": "MIN",
}

NFL_TEAMS: dict[str, tuple[str, str]] = {
    "ARI": ("Arizona Cardinals", "Cardinals"), "ATL": ("Atlanta Falcons", "Falcons"),
    "BAL": ("Baltimore Ravens", "Ravens"), "BUF": ("Buffalo Bills", "Bills"),
    "CAR": ("Carolina Panthers", "Panthers"), "CHI": ("Chicago Bears", "Bears"),
    "CIN": ("Cincinnati Bengals", "Bengals"), "CLE": ("Cleveland Browns", "Browns"),
    "DAL": ("Dallas Cowboys", "Cowboys"), "DEN": ("Denver Broncos", "Broncos"),
    "DET": ("Detroit Lions", "Lions"), "GB": ("Green Bay Packers", "Packers"),
    "HOU": ("Houston Texans", "Texans"), "IND": ("Indianapolis Colts", "Colts"),
    "JAX": ("Jacksonville Jaguars", "Jaguars"), "KC": ("Kansas City Chiefs", "Chiefs"),
    "LV": ("Las Vegas Raiders", "Raiders"), "LAC": ("Los Angeles Chargers", "Chargers"),
    "LAR": ("Los Angeles Rams", "Rams"), "MIA": ("Miami Dolphins", "Dolphins"),
    "MIN": ("Minnesota Vikings", "Vikings"), "NE": ("New England Patriots", "Patriots"),
    "NO": ("New Orleans Saints", "Saints"), "NYG": ("New York Giants", "Giants"),
    "NYJ": ("New York Jets", "Jets"), "PHI": ("Philadelphia Eagles", "Eagles"),
    "PIT": ("Pittsburgh Steelers", "Steelers"), "SF": ("San Francisco 49ers", "49ers"),
    "SEA": ("Seattle Seahawks", "Seahawks"), "TB": ("Tampa Bay Buccaneers", "Buccaneers"),
    "TEN": ("Tennessee Titans", "Titans"), "WSH": ("Washington Commanders", "Commanders"),
}

_NFL_ALIASES = {
    "WAS": "WSH", "JAC": "JAX", "LA": "LAR", "GNB": "GB", "KAN": "KC", "KCC": "KC", "LVR": "LV",
    "NWE": "NE", "NOR": "NO", "SFO": "SF", "TAM": "TB", "OAK": "LV", "SD": "LAC", "STL": "LAR",
    "NINERS": "SF", "BUCS": "TB", "PATS": "NE", "PHILLY": "PHI",
}

TEAMS = {"nba": NBA_TEAMS, "nfl": NFL_TEAMS}
_LOOKUPS: dict[str, dict[str, str]] = {}
for _sport, _table, _al in (("nba", NBA_TEAMS, _ALIASES), ("nfl", NFL_TEAMS, _NFL_ALIASES)):
    _lk: dict[str, str] = {}
    for _abbr, (_full, _nick) in _table.items():
        for _k in (_abbr, _full, _nick):
            _lk[_k.upper()] = _abbr
    for _k, _v in _al.items():
        _lk[_k.upper()] = _v
    _LOOKUPS[_sport] = _lk


def to_abbr(name: str | None, sport: str = "nba") -> str | None:
    """Map any team name, nickname or abbreviation to the canonical code for `sport`."""
    if not name:
        return None
    key = name.strip().upper()
    lookup = _LOOKUPS[sport]
    if key in lookup:
        return lookup[key]
    for abbr, (full, nick) in TEAMS[sport].items():
        if nick.upper() in key or full.upper() in key:
            return abbr
    return None
