COINGECKO_BASE = "https://api.coingecko.com/api/v3"

COINS = {
    "Bitcoin (BTC)":    "bitcoin",
    "Ethereum (ETH)":   "ethereum",
    "BNB (BNB)":        "binancecoin",
    "Solana (SOL)":     "solana",
    "Cardano (ADA)":    "cardano",
    "Avalanche (AVAX)": "avalanche-2",
    "Polygon (POL)":    "polygon-ecosystem-token",
    "Chainlink (LINK)": "chainlink",
    "Uniswap (UNI)":    "uniswap",
    "Aave (AAVE)":      "aave",
    "Maker (MKR)":      "maker",
    "Dogecoin (DOGE)":  "dogecoin",
}

# Etykieta → liczba dni (None = zakres niestandardowy)
RANGES = {
    "24 godziny": 1,
    "7 dni":      7,
    "30 dni":     30,
    "90 dni":     90,
    "1 rok":      365,
}

DARK = {
    "bg":        "#0d0d0d",
    "panel":     "#141414",
    "panel2":    "#1a1a1a",
    "grid":      "#222222",
    "border":    "#2a2a2a",
    "text":      "#cccccc",
    "text2":     "#888888",
    "text3":     "#555555",
    "accent":    "#00c896",
    "accent_fg": "#06251d",
    "up":        "#00c896",
    "down":      "#ff4d4d",
    "ma7":       "#f5a623",
    "ma25":      "#a78bfa",
    "bb":        "#4a90d9",
    "vol":       "#3a4a6a",
    "hover_fg":  "#ffffff",
    "statusbar": "#0a0a0a",
}

LIGHT = {
    "bg":        "#ffffff",
    "panel":     "#f5f6f8",
    "panel2":    "#eceef2",
    "grid":      "#e4e7ec",
    "border":    "#d3d7de",
    "text":      "#1f2430",
    "text2":     "#5b6270",
    "text3":     "#9aa1ad",
    "accent":    "#0aa87f",
    "accent_fg": "#f4fffb",
    "up":        "#0aa87f",
    "down":      "#d64545",
    "ma7":       "#d98e1f",
    "ma25":      "#7c5cff",
    "bb":        "#3b82c4",
    "vol":       "#7f93b8",
    "hover_fg":  "#151a22",
    "statusbar": "#e8eaee",
}


def theme_swap(from_theme, to_theme):
    return {
        from_theme[key]: to_theme[key]
        for key in from_theme
        if from_theme[key] != to_theme[key]
    }


C_BG        = LIGHT["bg"]
C_PANEL     = LIGHT["panel"]
C_PANEL2    = LIGHT["panel2"]
C_GRID      = LIGHT["grid"]
C_BORDER    = LIGHT["border"]
C_TEXT      = LIGHT["text"]
C_TEXT2     = LIGHT["text2"]
C_TEXT3     = LIGHT["text3"]

C_ACCENT    = LIGHT["accent"]
C_ACCENT_FG = LIGHT["accent_fg"]

C_UP     = LIGHT["up"]
C_DOWN   = LIGHT["down"]
C_MA7    = LIGHT["ma7"]
C_MA25   = LIGHT["ma25"]
C_BB     = LIGHT["bb"]
C_VOL    = LIGHT["vol"]

C_HOVER_FG  = LIGHT["hover_fg"]
C_STATUSBAR = LIGHT["statusbar"]
