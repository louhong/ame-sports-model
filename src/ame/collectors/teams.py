"""NBA team name normalisation. Every source names teams differently."""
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

_LOOKUP: dict[str, str] = {}
for _abbr, (_full, _nick) in NBA_TEAMS.items():
    for _k in (_abbr, _full, _nick):
        _LOOKUP[_k.upper()] = _abbr
for _k, _v in _ALIASES.items():
    _LOOKUP[_k.upper()] = _v


def to_abbr(name: str | None) -> str | None:
    """Map any team name, nickname or abbreviation to the canonical 3-letter code."""
    if not name:
        return None
    key = name.strip().upper()
    if key in _LOOKUP:
        return _LOOKUP[key]
    for abbr, (full, nick) in NBA_TEAMS.items():
        if nick.upper() in key or full.upper() in key:
            return abbr
    return None
