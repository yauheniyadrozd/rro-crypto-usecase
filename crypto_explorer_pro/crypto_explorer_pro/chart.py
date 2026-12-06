import tkinter as tk
from tkinter import ttk
from datetime import datetime, timedelta
import os
import time
import threading

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.widgets import SpanSelector
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import pandas as pd

from .config import (
    C_BG, C_PANEL, C_PANEL2, C_GRID, C_BORDER,
    C_TEXT, C_TEXT2, C_TEXT3,
    C_ACCENT, C_ACCENT_FG,
    C_UP, C_DOWN, C_MA7, C_MA25, C_BB, C_VOL,
    C_HOVER_FG, C_STATUSBAR,
    DARK, LIGHT, theme_swap,
    COINS, RANGES,
)
from .api import CoinGecko, APIError
from .indicators import add_indicators, compute_stats
from .portfolio import Portfolio, Holding, rebalance_plan, COIN_IDS, LABELS
from .rl.policies import build_rebalance_timeline
from .rl.data import fetch_multi_asset_dataset
from .optimization import (
    LOT_SIZE, MAX_ENUM_N, FORECAST_WINDOW, COST_FACTORS, PROFIT_FACTORS, SCENARIO_LABELS,
    build_params, solve, run_stress_scenarios, verify_result,
)
from .report import export_report, load_market_runner

FONT_MONO   = ("Courier New", 10)
FONT_MONO_B = ("Courier New", 10, "bold")
FONT_MONO_L = ("Courier New", 14, "bold")
FONT_MONO_XL = ("Courier New", 22, "bold")
FONT_UI    = ("Segoe UI", 9)
FONT_UI_B  = ("Segoe UI", 9, "bold")
FONT_UI_S  = ("Segoe UI", 8)


def _fmt_price(v: float) -> str:
    if abs(v) >= 10_000:
        return f"${v:,.0f}"
    if abs(v) >= 1:
        return f"${v:,.4f}"
    return f"${v:.6f}"

def _fmt_price_ax(v: float, _=None) -> str:
    if abs(v) >= 10_000:
        return f"{v:,.0f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.5f}"

def _fmt_vol(v: float) -> str:
    if v >= 1e9:
        return f"${v/1e9:.2f}B"
    return f"${v/1e6:.1f}M"

def _style_ax(ax, df: pd.DataFrame, *, yright: bool = True):
    ax.set_facecolor(C_PANEL)
    ax.grid(True, color=C_GRID, lw=0.4, ls="--", alpha=0.7)
    ax.tick_params(colors=C_TEXT2, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_BORDER)

    if yright:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_price_ax))

    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    ax.tick_params(axis="x", colors=C_TEXT2, labelsize=8, rotation=0)


_PALETTE_GLOBALS = {
    "bg": "C_BG",
    "panel": "C_PANEL",
    "panel2": "C_PANEL2",
    "grid": "C_GRID",
    "border": "C_BORDER",
    "text": "C_TEXT",
    "text2": "C_TEXT2",
    "text3": "C_TEXT3",
    "accent": "C_ACCENT",
    "accent_fg": "C_ACCENT_FG",
    "up": "C_UP",
    "down": "C_DOWN",
    "ma7": "C_MA7",
    "ma25": "C_MA25",
    "bb": "C_BB",
    "vol": "C_VOL",
    "hover_fg": "C_HOVER_FG",
    "statusbar": "C_STATUSBAR",
}


def _set_palette_globals(palette):
    for key, name in _PALETTE_GLOBALS.items():
        globals()[name] = palette[key]


def _recolor_widgets(widget, swap):
    for opt in ("bg", "fg", "activebackground", "activeforeground",
                "selectcolor", "troughcolor", "highlightbackground",
                "insertbackground"):
        try:
            value = widget.cget(opt)
        except tk.TclError:
            continue
        if isinstance(value, str):
            mapped = swap.get(value.lower())
            if mapped:
                try:
                    widget.configure(**{opt: mapped})
                except tk.TclError:
                    pass
    for child in widget.winfo_children():
        _recolor_widgets(child, swap)


class App:
    def __init__(self):
        self._client   = CoinGecko()
        self._df: pd.DataFrame | None = None
        self._loading = False
        self._portfolio = Portfolio()
        self._rl_models = None

        self._last_sub: pd.DataFrame | None = None
        self._last_t0 = None
        self._last_t1 = None
        self._vlines: list = []

        self._build_root()
        self._build_sidebar()
        self._build_charts_area()
        self._build_opt_tab()
        self._build_portfolio_tab()
        self._build_agents_tab()
        self._build_statusbar()

        self._load_data()

    def _build_root(self):
        self._theme = "light"
        self.root = tk.Tk()
        self.root.title("Crypto Explorer Pro")
        self.root.configure(bg=C_BG)
        self.root.geometry("1400x820")
        self.root.minsize(1100, 700)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        hdr = tk.Frame(self.root, bg=C_PANEL2, height=56)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)

        self._lbl_coin = tk.Label(
            hdr, text="─", bg=C_PANEL2, fg=C_TEXT,
            font=FONT_MONO_XL, anchor="w", padx=20,
        )
        self._lbl_coin.pack(side=tk.LEFT)

        self._lbl_price = tk.Label(
            hdr, text="", bg=C_PANEL2, fg=C_TEXT,
            font=("Courier New", 18, "bold"), anchor="w",
        )
        self._lbl_price.pack(side=tk.LEFT, padx=(4, 0))

        self._lbl_change = tk.Label(
            hdr, text="", bg=C_PANEL2, fg=C_TEXT2,
            font=FONT_MONO_L, anchor="w", padx=10,
        )
        self._lbl_change.pack(side=tk.LEFT)

        self._theme_btn = tk.Canvas(
            hdr, width=34, height=34, bg=C_PANEL2,
            highlightthickness=0, bd=0, cursor="hand2",
        )
        self._theme_btn.pack(side=tk.RIGHT, padx=(0, 16))
        self._theme_btn.bind("<Button-1>", lambda _e: self._toggle_theme())
        self._draw_theme_icon()

        tk.Frame(self.root, bg=C_BORDER, height=1).pack(fill=tk.X)

        self._style = ttk.Style()
        self._style.theme_use('default')
        self._style.configure('TNotebook', background=C_BG, borderwidth=0)
        self._style.configure('TNotebook.Tab', background=C_PANEL, foreground=C_TEXT2, padding=[15, 6], borderwidth=0, font=FONT_UI_B)
        self._style.map('TNotebook.Tab', background=[('selected', C_BORDER)], foreground=[('selected', C_TEXT)])

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._main = tk.Frame(self.notebook, bg=C_BG)
        self._tab_opt = tk.Frame(self.notebook, bg=C_BG)
        self._tab_portfolio = tk.Frame(self.notebook, bg=C_BG)
        self._tab_agents = tk.Frame(self.notebook, bg=C_BG)

        self.notebook.add(self._tab_opt, text="  1. Optymalizacja  ")
        self.notebook.add(self._tab_portfolio, text="  2. Portfel  ")
        self.notebook.add(self._tab_agents, text="  3. Agenci RL  ")
        self.notebook.add(self._main, text="  4. Analiza Rynku  ")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self.notebook.select(self._tab_opt)

    def _on_tab_changed(self, _event=None):
        try:
            current = self.notebook.nametowidget(self.notebook.select())
        except Exception:
            return
        if current is self._tab_portfolio:
            if self._pf_is_stale():
                self._pf_refresh()
            if not getattr(self, "_pf_stress_done", False):
                self._pf_run_stress()
        elif current is self._tab_opt:
            self._opt_refresh_if_stale()
        elif current is self._tab_agents:
            if getattr(self, "_ag_timeline", None) is None:
                self._ag_rebuild()

    def _toggle_theme(self):
        self._apply_theme("dark" if self._theme == "light" else "light")

    def _apply_theme(self, name):
        if name == self._theme:
            return
        old = self._theme
        self._theme = name
        old_pal = DARK if old == "dark" else LIGHT
        new_pal = DARK if name == "dark" else LIGHT

        _set_palette_globals(new_pal)

        swap = theme_swap(old_pal, new_pal)
        _recolor_widgets(self.root, swap)
        self._recolor_menu()
        self._restyle_ttk()
        self._reconfigure_tags()
        self._restyle_figures()
        self._draw_theme_icon()

    def _draw_theme_icon(self):
        c = self._theme_btn
        c.delete("all")
        fg = C_TEXT
        bg = C_PANEL2
        if self._theme == "light":
            cx = cy = 17
            c.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill=fg, outline=fg)
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0),
                           (-1, -1), (1, -1), (-1, 1), (1, 1)):
                x1 = cx + dx * 9
                y1 = cy + dy * 9
                x2 = cx + dx * 13
                y2 = cy + dy * 13
                c.create_line(x1, y1, x2, y2, fill=fg, width=2, capstyle=tk.ROUND)
        else:
            c.create_oval(7, 9, 23, 25, fill=fg, outline=fg)
            c.create_oval(14, 5, 27, 18, fill=bg, outline=bg)

    def _recolor_menu(self):
        menu = getattr(self, "_coin_menu", None)
        if menu is None:
            return
        menu.config(bg=C_PANEL, fg=C_TEXT, activebackground=C_PANEL2,
                    activeforeground=C_TEXT)
        menu["menu"].config(bg=C_PANEL, fg=C_TEXT, font=FONT_UI)

    def _restyle_ttk(self):
        self._style.theme_use('default')
        self._style.configure('TNotebook', background=C_BG, borderwidth=0)
        self._style.configure('TNotebook.Tab', background=C_PANEL,
                              foreground=C_TEXT2, padding=[15, 6], borderwidth=0,
                              font=FONT_UI_B)
        self._style.map('TNotebook.Tab', background=[('selected', C_BORDER)],
                        foreground=[('selected', C_TEXT)])
        self._style.configure('Treeview', background=C_PANEL,
                              fieldbackground=C_PANEL, foreground=C_TEXT,
                              borderwidth=0, rowheight=24)
        self._style.configure('Treeview.Heading', background=C_PANEL2,
                              foreground=C_TEXT2, font=FONT_UI_B, borderwidth=0,
                              relief='flat')
        self._style.map('Treeview', background=[('selected', C_BORDER)],
                        foreground=[('selected', C_TEXT)])

    def _reconfigure_tags(self):
        self._opt_verify.tag_configure("hdr", foreground=C_TEXT3)
        self._opt_verify.tag_configure("ok", foreground=C_TEXT)
        self._opt_verify.tag_configure("bad", foreground=C_DOWN)
        self._ag_table.tag_configure("final", background=C_BORDER,
                                     foreground=C_TEXT)

    def _restyle_figures(self):
        self.fig.set_facecolor(C_BG)
        self.fig_agents.set_facecolor(C_BG)
        if self._df is not None:
            self._redraw_all()
        if getattr(self, "_ag_timeline", None):
            self._ag_draw()
        else:
            self.canvas.draw_idle()
            self.canvas_agents.draw_idle()

    def _build_sidebar(self):
        info = tk.Frame(self._main, bg=C_PANEL)
        info.pack(side=tk.TOP, fill=tk.X)
        tk.Label(info, text="WIDOK POMOCNICZY — JEDNO AKTYWO", bg=C_PANEL, fg=C_TEXT,
                 font=("Courier New", 10, "bold"), anchor="w").pack(fill=tk.X, padx=16, pady=(10, 0))
        tk.Label(info, text="Analiza techniczna pojedynczej monety (cena, MA, RSI, Bollinger) — "
                            "tylko do podejrzenia aktywa osobno. Przepływ decyzyjny zaczyna się "
                            "w zakładce 1. Optymalizacja.",
                 bg=C_PANEL, fg=C_TEXT2, font=FONT_UI, anchor="w", justify="left",
                 wraplength=1100).pack(fill=tk.X, padx=16, pady=(2, 10))

        sidebar = tk.Frame(self._main, bg=C_PANEL2, width=220)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 1))
        sidebar.pack_propagate(False)

        def section(label: str):
            tk.Frame(sidebar, bg=C_PANEL2, height=10).pack(fill=tk.X)
            tk.Label(
                sidebar, text=label.upper(),
                bg=C_PANEL2, fg=C_TEXT3,
                font=("Courier New", 8, "bold"),
                anchor="w", padx=14, pady=2,
            ).pack(fill=tk.X)
            tk.Frame(sidebar, bg=C_BORDER, height=1).pack(fill=tk.X, padx=14)

        section("Kryptowaluta")

        self._coin_var = tk.StringVar(value=list(COINS.keys())[0])
        coin_menu = tk.OptionMenu(
            sidebar, self._coin_var, *COINS.keys(),
            command=lambda _: self._on_coin_change(),
        )
        coin_menu.config(
            bg=C_PANEL, fg=C_TEXT, font=FONT_UI,
            activebackground=C_PANEL2, activeforeground=C_TEXT,
            relief="flat", bd=0, highlightthickness=0,
            indicatoron=True, width=22,
        )
        coin_menu["menu"].config(bg=C_PANEL, fg=C_TEXT, font=FONT_UI)
        coin_menu.pack(fill=tk.X, padx=10, pady=6)
        self._coin_menu = coin_menu

        section("Zakres czasu")

        self._range_var = tk.StringVar(value=list(RANGES.keys())[0])
        for label in RANGES:
            rb = tk.Radiobutton(
                sidebar, text=f"  {label}",
                variable=self._range_var, value=label,
                bg=C_PANEL2, fg=C_TEXT2,
                selectcolor=C_BG,
                activebackground=C_PANEL2, activeforeground=C_TEXT,
                font=FONT_UI, anchor="w",
                command=self._on_range_change,
            )
            rb.pack(fill=tk.X, padx=14, pady=1)

        self._custom_rb = tk.Radiobutton(
            sidebar, text="  Niestandardowy",
            variable=self._range_var, value="custom",
            bg=C_PANEL2, fg=C_TEXT2,
            selectcolor=C_BG,
            activebackground=C_PANEL2, activeforeground=C_TEXT,
            font=FONT_UI, anchor="w",
            command=self._on_range_change,
        )
        self._custom_rb.pack(fill=tk.X, padx=14, pady=(1, 0))

        self._date_frame = tk.Frame(sidebar, bg=C_PANEL2)
        self._date_frame.pack(fill=tk.X, padx=14, pady=(4, 0))

        today = datetime.now()
        ago30 = today - timedelta(days=30)

        for attr, lbl, default in (
            ("_date_from", "Od:", ago30),
            ("_date_to",   "Do:", today),
        ):
            row = tk.Frame(self._date_frame, bg=C_PANEL2)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=lbl, bg=C_PANEL2, fg=C_TEXT2,
                     font=FONT_UI_S, width=4, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value=default.strftime("%Y-%m-%d"))
            ent = tk.Entry(row, textvariable=var, font=FONT_UI_S,
                           bg=C_PANEL, fg=C_TEXT, insertbackground=C_TEXT,
                           relief="flat", bd=4, width=12)
            ent.pack(side=tk.LEFT)
            setattr(self, attr, var)

        self._btn(self._date_frame, "Załaduj zakres", self._on_custom_range,
                  fill=tk.X, pady=(6, 0))

        self._toggle_date_frame()

        section("Statystyki")

        self._stats_vars: dict[str, tk.StringVar] = {}
        stats_labels = [
            ("Otwarcie",   "open"),
            ("Zamknięcie", "close"),
            ("Minimum",    "low"),
            ("Maksimum",   "high"),
            ("MA 7",       "ma7"),
            ("MA 25",      "ma25"),
            ("RSI (14)",   "rsi"),
            ("Zmienność",  "vol"),
            ("Śr. wolumen","avgvol"),
            ("MDD",        "mdd"),
            ("CVaR (5%)",  "cvar"),
            ("Sortino",    "sortino"),
        ]
        for label, key in stats_labels:
            row = tk.Frame(sidebar, bg=C_PANEL2)
            row.pack(fill=tk.X, padx=14, pady=1)
            tk.Label(row, text=label, bg=C_PANEL2, fg=C_TEXT3,
                     font=FONT_UI_S, width=12, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value="─")
            self._stats_vars[key] = var
            tk.Label(row, textvariable=var, bg=C_PANEL2, fg=C_TEXT,
                     font=("Courier New", 8), anchor="e").pack(side=tk.RIGHT)

        self._lbl_status = tk.Label(
            sidebar, text="", bg=C_PANEL2, fg=C_TEXT2,
            font=FONT_UI_S, anchor="w", padx=14, wraplength=196,
        )
        self._lbl_status.pack(fill=tk.X, pady=(12, 4))

    def _build_charts_area(self):
        charts_frame = tk.Frame(self._main, bg=C_BG)
        charts_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = plt.figure(figsize=(14, 8), dpi=96, facecolor=C_BG)
        self.fig.subplots_adjust(
            left=0.02, right=0.93, top=0.96, bottom=0.08,
            hspace=0.35,
        )

        from matplotlib.gridspec import GridSpec
        gs = GridSpec(
            4, 1, figure=self.fig,
            height_ratios=[45, 12, 13, 25],
            hspace=0.35,
        )
        self.ax_price  = self.fig.add_subplot(gs[0])
        self.ax_vol    = self.fig.add_subplot(gs[1], sharex=self.ax_price)
        self.ax_rsi    = self.fig.add_subplot(gs[2], sharex=self.ax_price)
        self.ax_zoom   = self.fig.add_subplot(gs[3])

        self.canvas = FigureCanvasTkAgg(self.fig, master=charts_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _btn(self, parent, text, command, *, primary=False, **pack_kw):
        if primary:
            bg, fg, abg, afg = C_ACCENT, C_ACCENT_FG, C_ACCENT, C_ACCENT_FG
        else:
            bg, fg, abg, afg = C_BORDER, C_TEXT, C_PANEL, C_HOVER_FG
        btn = tk.Button(
            parent, text=text, command=command,
            bg=bg, fg=fg, activebackground=abg, activeforeground=afg,
            font=FONT_MONO_B, relief="flat", bd=0, cursor="hand2", pady=6,
        )
        btn.pack(**pack_kw)
        return btn

    def _build_opt_tab(self):
        opt_sidebar = tk.Frame(self._tab_opt, bg=C_PANEL2, width=300)
        opt_sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 1))
        opt_sidebar.pack_propagate(False)

        canvas = tk.Canvas(opt_sidebar, bg=C_PANEL2, highlightthickness=0, bd=0)
        scroll = tk.Scrollbar(opt_sidebar, orient=tk.VERTICAL, command=canvas.yview,
                              bg=C_PANEL, troughcolor=C_PANEL2,
                              activebackground=C_BORDER, highlightthickness=0, bd=0,
                              width=10)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        canvas.configure(yscrollcommand=scroll.set)

        inner = tk.Frame(canvas, bg=C_PANEL2)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfigure(window_id, width=e.width))

        def _opt_wheel(event):
            # Scroll the sidebar only while the pointer is over it.
            widget = self.root.winfo_containing(event.x_root, event.y_root)
            while widget is not None:
                if widget is canvas:
                    canvas.yview_scroll(int(-event.delta / 120), "units")
                    return
                widget = getattr(widget, "master", None)

        self.root.bind_all("<MouseWheel>", _opt_wheel, add="+")

        opt_sidebar = inner
        self._opt_sidebar = inner

        tk.Frame(opt_sidebar, bg=C_PANEL2, height=10).pack(fill=tk.X)
        tk.Label(opt_sidebar, text="PARAMETRY MODELU", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 10, "bold")).pack(pady=10)
        tk.Frame(opt_sidebar, bg=C_BORDER, height=1).pack(fill=tk.X, padx=14)

        self.var_C = self._add_opt_slider("Budżet C (USD):", LOT_SIZE, LOT_SIZE * 12, 500.0, 10.0)
        self.var_R = self._add_opt_slider("Limit ryzyka R_max:", 0.0, 4.0, 2.0, 0.05)
        self.var_k = self._add_opt_slider("Budżet korekt k (globalny):", 0.0, 8.0, 2.0, 1.0)
        self.var_l = self._add_opt_slider("Budżet korekt l (w klasie):", 0.0, 8.0, 1.0, 1.0)
        self.var_min = self._add_opt_slider("Min. liczba pozycji:", 0.0, 8.0, 3.0, 1.0)

        tk.Frame(opt_sidebar, bg=C_BORDER, height=1).pack(fill=tk.X, padx=14, pady=(10, 0))
        tk.Label(opt_sidebar, text="METODA ROZWIĄZANIA", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 8, "bold"), anchor="w").pack(fill=tk.X, padx=14, pady=(8, 2))
        self.var_method = tk.StringVar(value="auto")
        for value, label in (("auto", "Auto (dokładna do 12 aktywów)"),
                             ("exhaustive", "Dokładna (2^N, wszystkie podzbiory)"),
                             ("vns", "VNS (metaheurystyka)")):
            tk.Radiobutton(
                opt_sidebar, text=f"  {label}", variable=self.var_method, value=value,
                bg=C_PANEL2, fg=C_TEXT2, selectcolor=C_BG,
                activebackground=C_PANEL2, activeforeground=C_TEXT,
                font=FONT_UI_S, anchor="w", highlightthickness=0, bd=0,
                command=self._opt_on_param_change,
            ).pack(fill=tk.X, padx=10)

        self._btn(opt_sidebar, "  Oblicz optymalny portfel  ", self._opt_compute,
                  primary=True, fill=tk.X, padx=14, pady=(20, 6))
        self._btn(opt_sidebar, "  Zastosuj jako portfel startowy  ", self._opt_apply,
                  fill=tk.X, padx=14, pady=(0, 6))
        self._btn(opt_sidebar, "  Pokaż rebalancing (Agenci RL)  ", self._on_show_agents,
                  fill=tk.X, padx=14, pady=(0, 6))

        tk.Frame(opt_sidebar, bg=C_BORDER, height=1).pack(fill=tk.X, padx=14, pady=(10, 0))
        tk.Label(opt_sidebar, text="WŁASNY PORTFEL", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 8, "bold"), anchor="w").pack(fill=tk.X, padx=14, pady=(8, 2))
        self._btn(opt_sidebar, "  Edytuj posiadane pozycje…  ", self._opt_edit_holdings,
                  fill=tk.X, padx=14, pady=(2, 4))
        self._btn(opt_sidebar, "  Pomiń optymalizację — tylko RL  ", self._opt_rl_only,
                  fill=tk.X, padx=14, pady=(0, 8))

        self._opt_status = tk.Label(opt_sidebar, text="", bg=C_PANEL2, fg=C_TEXT2, font=FONT_UI_S,
                                    wraplength=270, justify="left", anchor="w")
        self._opt_status.pack(fill=tk.X, padx=14, pady=(4, 0))

        tk.Frame(opt_sidebar, bg=C_PANEL2, height=10).pack(fill=tk.X)
        tk.Label(opt_sidebar, text="STRUKTURA 3×3 (scenariusze × klasy)", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 10, "bold"), anchor="w").pack(fill=tk.X, padx=14, pady=(12, 0))
        self._opt_matrix = tk.Text(opt_sidebar, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 7),
                                   height=11, relief="flat", bd=4, wrap="word", state="disabled")
        self._opt_matrix.pack(fill=tk.X, padx=14, pady=(4, 10))
        self._opt_show_matrix()

        opt_main = tk.Frame(self._tab_opt, bg=C_BG)
        opt_main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(opt_main, text="WYNIK OPTYMALIZACJI", bg=C_BG, fg=C_TEXT3,
                 font=("Courier New", 11, "bold"), anchor="w").pack(fill=tk.X, padx=16, pady=(14, 2))
        self._opt_results = tk.Text(opt_main, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 9),
                                    relief="flat", bd=4, wrap="word", state="disabled")
        self._opt_results.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 6))

        verify_frame = tk.Frame(opt_main, bg=C_BG)
        verify_frame.pack(fill=tk.X, padx=16, pady=(0, 6))
        self._opt_verify_lbl = tk.Label(verify_frame, text="WERYFIKACJA OGRANICZEŃ", bg=C_BG,
                                        fg=C_TEXT3, font=("Courier New", 11, "bold"), anchor="w")
        self._opt_verify_lbl.pack(fill=tk.X)
        self._opt_verify = tk.Text(verify_frame, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 8),
                                    height=8, relief="flat", bd=4, wrap="word", state="disabled")
        self._opt_verify.pack(fill=tk.X)
        self._opt_verify.tag_configure("hdr", foreground=C_TEXT3)
        self._opt_verify.tag_configure("ok", foreground=C_TEXT)
        self._opt_verify.tag_configure("bad", foreground=C_DOWN)
        self._opt_set_verify(
            "Policz portfel, aby sprawdzić budżet, ryzyko i limity korekt k/l.")

        self._opt_result = None
        self._opt_set_text("Kliknij „Oblicz optymalny portfel”, aby wyznaczyć alokację\n"
                           "modelem (3.1)–(3.6) i odpornym (3.9)–(3.17).")

    def _add_opt_slider(self, label, from_, to, default, resolution=0.1):
        tk.Label(self._opt_sidebar_root(), text=label, bg=C_PANEL2, fg=C_TEXT2,
                 font=FONT_UI).pack(anchor="w", padx=14, pady=(10, 0))
        var = tk.DoubleVar(value=default)
        scale = tk.Scale(
            self._opt_sidebar_root(), from_=from_, to=to, resolution=resolution,
            orient=tk.HORIZONTAL, variable=var,
            bg=C_PANEL2, fg=C_TEXT, highlightthickness=0, bd=0,
            command=self._opt_on_param_change,
        )
        scale.pack(fill=tk.X, padx=14, pady=2)
        return var

    def _opt_sidebar_root(self):
        return self._opt_sidebar

    def _opt_show_matrix(self):
        lines = ["KLASY: K1=Layer-1  K2=Exchange  K3=DeFi", ""]
        lines.append("KOSZT (wiersz = scenariusz):")
        for m, s in enumerate(SCENARIO_LABELS):
            lines.append(f"  {s:<12} " + "  ".join(f"{COST_FACTORS[m][c]:.2f}" for c in range(3)))
        lines.append("")
        lines.append("ZYSK:")
        for m, s in enumerate(SCENARIO_LABELS):
            lines.append(f"  {s:<12} " + "  ".join(f"{PROFIT_FACTORS[m][c]:.2f}" for c in range(3)))
        self._opt_matrix.config(state="normal")
        self._opt_matrix.delete("1.0", tk.END)
        self._opt_matrix.insert("1.0", "\n".join(lines))
        self._opt_matrix.config(state="disabled")

    def _opt_frames(self):
        frames = getattr(self, "_ag_frames", None)
        if frames is None:
            frames = fetch_multi_asset_dataset(COIN_IDS, days=365, cache_dir="data_cache")
            self._ag_frames = frames
        return frames

    def _opt_params_key(self):
        return (self.var_C.get(), self.var_R.get(), int(self.var_k.get()),
                int(self.var_l.get()), int(self.var_min.get()),
                self.var_method.get())

    def _opt_on_param_change(self, *_):
        if getattr(self, "_opt_result", None) is None:
            return
        self._opt_schedule_compute()

    def _opt_schedule_compute(self):
        job = getattr(self, "_opt_job", None)
        if job is not None:
            self.root.after_cancel(job)
        self._opt_job = self.root.after(400, self._opt_run_scheduled)

    def _opt_run_scheduled(self):
        self._opt_job = None
        if getattr(self, "_opt_busy", False):
            self._opt_job = self.root.after(400, self._opt_run_scheduled)
            return
        self._opt_compute()

    def _opt_refresh_if_stale(self):
        if getattr(self, "_opt_result", None) is None:
            return
        if self._opt_params_key() == getattr(self, "_opt_computed_key", None):
            return
        if not getattr(self, "_opt_busy", False):
            self._opt_compute()

    def _opt_compute(self):
        if getattr(self, "_opt_busy", False):
            return
        self._opt_busy = True
        self._opt_set_status("Aktualizacja wyniku…")
        key = self._opt_params_key()
        threading.Thread(target=self._opt_compute_thread, args=(key,), daemon=True).start()

    def _opt_compute_thread(self, key):
        try:
            frames = self._opt_frames()
            params = build_params(frames, COIN_IDS, labels=LABELS)
            C, R, k, l, min_assets, method = key
            result = solve(params["q"], params["w"], params["r"], params["a"], C, R, k, l,
                           class_of=params["class_of"], min_assets=min_assets,
                           labels=params["labels"], method=method)
            self.root.after(0, self._opt_on_result, params, result, C, R, k, l,
                            min_assets, key)
        except Exception as e:
            self.root.after(0, self._opt_on_error, f"✗ {e}")

    def _opt_on_error(self, msg):
        self._opt_busy = False
        self._opt_set_status(msg, C_DOWN)

    def _opt_on_result(self, params, result, C, R, k, l, min_assets, key):
        self._opt_busy = False
        self._opt_result = result
        self._opt_params = params
        self._opt_computed_key = key
        window = min(params.get("window") or [FORECAST_WINDOW])
        self._opt_set_text(self._format_result(result, C, R, k, l, min_assets, window))
        self._opt_show_verify(verify_result(params, result, C, R, k, l, min_assets))
        if not getattr(self, "_opt_autoseeded", False) and self._portfolio_is_empty():
            self._opt_autoseeded = True
            self._opt_apply(switch=False)
        self._opt_set_status("Portfel optymalny wyznaczony.")

    @staticmethod
    def _format_result(result, C, R, k, l, min_assets, window=None) -> str:
        det = result["deterministic"]
        rob = result["robust"]
        method = result.get("method", "—")
        names = {"exhaustive": "dokładna (2^N, wszystkie podzbiory)", "vns": "VNS",
                 "auto": "auto"}
        stats = rob.get("stats", {})
        lines = [f"Pozycja: {LOT_SIZE:g} USD  |  budżet C={C:g}  |  R_max={R:g}  |  k={k}  |  l={l}"
                 f"  |  min={min_assets}", ""]
        if window is not None:
            note = ("" if window >= FORECAST_WINDOW
                    else f"  (krótka historia — pełne {FORECAST_WINDOW} dni niedostępne)")
            lines.append(f"Horyzont momentum: {window} dni{note}")
        lines.append(
            f"Metoda: {names.get(method, method)}  |  czas: {stats.get('seconds', 0):.3f} s"
            f"  |  ewaluacje: {stats.get('evaluations', 0)}"
            f"  |  sąsiedztwa: {stats.get('sweeps', 0)}"
            + (f"  |  perturbacje: {stats['shakes']}" if stats.get("shakes") else "")
        )
        lines.append("")

        lines.append("DETERMINISTYCZNIE (3.1)–(3.6):")
        if not det["feasible"]:
            lines.append(f"  ✗ {det['reason']}")
        elif not det["selected"]:
            lines.append("  Portfel pusty (zysk 0).")
        else:
            lines.append(f"  Wybrano: {', '.join(det['selected'])}")
            lines.append(f"  Zysk: {det['objective']:.2f}   Koszt: {det['total_cost']:.2f}"
                         f"   Ryzyko: {det['total_risk']:.3f}")
        lines.append("")

        lines.append("ODPORNIE (3.9)–(3.17):")
        if not rob["feasible"]:
            lines.append(f"  ✗ {rob['reason']}")
        elif not rob["selected"]:
            lines.append("  Portfel pusty — żadna pozycja nie jest odporna.")
        else:
            lines.append(f"  Portfel bazowy x*: {', '.join(rob['selected'])}")
            lines.append(f"  Zysk bazowy: {rob['base_profit']:.2f}   "
                         f"K (korekta): {rob['K']:.2f}   Razem: {rob['objective']:.2f}")
            worst = rob["per_scenario"][rob["worst_scenario"]]
            lines.append(f"  Najgorszy scenariusz: {worst['label']}")
            lines.append(f"  Korekta y*: {', '.join(worst['selected']) or 'brak'}")
            lines.append("")
            lines.append("  Korekty w scenariuszach:")
            for sc in rob["per_scenario"]:
                mark = "  [najgorszy]" if sc["scenario"] == rob["worst_scenario"] else ""
                lines.append(f"    {sc['label']:<12} -> {', '.join(sc['selected']) or 'brak':<40}"
                             f" (zysk {sc['inner_objective']:.2f}){mark}")
        return "\n".join(lines)

    def _opt_apply(self, switch: bool = True):
        result = getattr(self, "_opt_result", None)
        if result is None:
            self._opt_set_status("Najpierw oblicz portfel.", C_DOWN)
            return
        rob = result["robust"]
        det = result["deterministic"]
        x = rob["x"] if rob["feasible"] else (det["x"] if det["feasible"] else None)
        if not x or not any(x):
            self._opt_set_status("Brak pozycji do zastosowania (portfel pusty).", C_DOWN)
            return
        self._opt_set_status("Pobieranie cen i budowanie portfela…")
        threading.Thread(target=self._opt_apply_thread, args=(x, switch), daemon=True).start()

    def _opt_apply_thread(self, x, switch: bool = True):
        try:
            prices = self._client.get_current_prices(COIN_IDS)
            self._last_prices = prices
            holdings = []
            for i, cid in enumerate(COIN_IDS):
                px = float(prices.get(cid, 0.0))
                qty = LOT_SIZE / px if (x[i] and px > 0) else 0.0
                holdings.append(Holding(cid, LABELS[cid], qty, px if px > 0 else 0.0))
            self.root.after(0, self._opt_on_applied, holdings, switch)
        except Exception as e:
            self.root.after(0, self._opt_set_status, f"✗ {e}", C_DOWN)

    def _portfolio_is_empty(self) -> bool:
        return all(h.quantity <= 0 for h in self._portfolio.holdings)

    def _opt_on_applied(self, holdings, switch: bool = True):
        self._portfolio = Portfolio(holdings)
        self._ag_timeline = None
        self._pf_refresh()
        n = sum(1 for h in holdings if h.quantity > 0)
        self._opt_set_status(f"Portfel startowy ustawiony ({n} pozycji po {LOT_SIZE:g} USD).")
        if switch:
            self.notebook.select(self._tab_portfolio)
        self._update_flow_status(f"Portfel: z optymalizacji ({n} pozycji)")
        self._ag_rebuild()

    def _opt_rl_only(self):
        if self._portfolio_is_empty():
            self._opt_set_status("Portfel jest pusty — wpisz pozycje albo policz "
                                 "optymalizację.", C_DOWN)
            return
        self._ag_timeline = None
        self.notebook.select(self._tab_agents)
        self._ag_rebuild()
        self._pf_refresh()
        n = sum(1 for h in self._portfolio.holdings if h.quantity > 0)
        self._opt_set_status(f"Pominięto optymalizację — RL pracuje na bieżącym "
                             f"portfelu ({n} pozycji).")
        self._update_flow_status(f"Portfel: bieżący ({n} pozycji, tylko RL)")

    def _opt_edit_holdings(self):
        if getattr(self, "_hold_dialog", None) is not None:
            try:
                self._hold_dialog.lift()
                self._hold_dialog.focus_force()
                return
            except Exception:
                self._hold_dialog = None

        prices = getattr(self, "_last_prices", {}) or {}
        current = {h.coin_id: h for h in self._portfolio.holdings}
        proposal: set[str] = set()
        if self._portfolio_is_empty():
            result = getattr(self, "_opt_result", None)
            if result:
                rob, det = result["robust"], result["deterministic"]
                x = rob["x"] if rob["feasible"] else (det["x"] if det["feasible"] else None)
                if x:
                    proposal = {cid for i, cid in enumerate(COIN_IDS) if x[i]}

        dialog = tk.Toplevel(self.root)
        self._hold_dialog = dialog
        dialog.title("Posiadane pozycje")
        dialog.configure(bg=C_BG)
        dialog.transient(self.root)
        dialog.geometry("460x560")

        def close():
            self._hold_dialog = None
            dialog.destroy()

        dialog.protocol("WM_DELETE_WINDOW", close)

        tk.Label(dialog, text="POSIADANE POZYCJE", bg=C_BG, fg=C_TEXT,
                 font=("Courier New", 11, "bold"), anchor="w").pack(fill=tk.X, padx=14, pady=(12, 2))
        tk.Label(dialog, text="Ilość sztuk i cena zakupu. Puste lub 0 = brak pozycji. "
                              "Ceny podpowiedziane z ostatniego odczytu rynku.",
                 bg=C_BG, fg=C_TEXT2, font=FONT_UI_S, anchor="w",
                 justify="left", wraplength=420).pack(fill=tk.X, padx=14, pady=(0, 8))

        grid = tk.Frame(dialog, bg=C_BG)
        grid.pack(fill=tk.BOTH, expand=True, padx=14)
        heads = ("Waluta", "Ilość", "Cena zakupu (USD)")
        for col, text in enumerate(heads):
            tk.Label(grid, text=text, bg=C_BG, fg=C_TEXT3, font=FONT_UI_S,
                     anchor="w").grid(row=0, column=col, sticky="w", pady=(0, 4))

        rows = []
        for r, cid in enumerate(COIN_IDS, start=1):
            holding = current.get(cid) or Holding(cid, LABELS[cid], 0.0, 0.0)
            price = float(prices.get(cid, 0.0))
            qty = holding.quantity
            if qty <= 0 and cid in proposal and price > 0:
                qty = LOT_SIZE / price
            tk.Label(grid, text=LABELS[cid], bg=C_BG, fg=C_TEXT, font=FONT_MONO,
                     anchor="w", width=6).grid(row=r, column=0, sticky="w", pady=1)
            qty_var = tk.StringVar(value=f"{qty:g}")
            px_var = tk.StringVar(
                value=f"{holding.buy_price or price:.6f}")
            for col, var in ((1, qty_var), (2, px_var)):
                tk.Entry(grid, textvariable=var, font=FONT_UI_S,
                         bg=C_PANEL, fg=C_TEXT, insertbackground=C_TEXT,
                         relief="flat", bd=3, width=14).grid(
                    row=r, column=col, sticky="w", padx=(6, 0), pady=1)
            rows.append((cid, qty_var, px_var))

        tk.Label(grid, text="Wartość liczona z ilości × cena zakupu; P&L względem "
                            "bieżących cen rynkowych.",
                 bg=C_BG, fg=C_TEXT3, font=FONT_UI_S, anchor="w",
                 justify="left", wraplength=420).grid(
            row=len(rows) + 1, column=0, columnspan=3, sticky="w", pady=(8, 0))

        actions = tk.Frame(dialog, bg=C_BG)
        actions.pack(fill=tk.X, padx=14, pady=10)
        rl_var = tk.BooleanVar(value=True)
        tk.Checkbutton(actions, text="Po zapisie policz RL", variable=rl_var,
                       bg=C_BG, fg=C_TEXT, selectcolor=C_PANEL,
                       activebackground=C_BG, activeforeground=C_TEXT,
                       font=FONT_UI, anchor="w", highlightthickness=0, bd=0
                       ).pack(side=tk.LEFT)

        def save():
            holdings = []
            for cid, qty_var, px_var in rows:
                try:
                    qty = float(qty_var.get().replace(",", "."))
                except ValueError:
                    qty = 0.0
                try:
                    px = float(px_var.get().replace(",", "."))
                except ValueError:
                    px = 0.0
                holdings.append(Holding(cid, LABELS[cid], max(qty, 0.0), max(px, 0.0)))
            self._portfolio = Portfolio(holdings)
            self._ag_timeline = None
            self._pf_refresh()
            n = sum(1 for h in holdings if h.quantity > 0)
            self._opt_set_status(f"Portfel ustawiony ręcznie ({n} pozycji).")
            self._update_flow_status(f"Portfel: ręczny ({n} pozycji)")
            should_run_rl = rl_var.get()
            close()
            if should_run_rl:
                self._opt_rl_only()

        self._btn(actions, "  Anuluj  ", close, side=tk.RIGHT, padx=(6, 0))
        self._btn(actions, "  Zapisz  ", save, primary=True, side=tk.RIGHT)

    def _update_flow_status(self, text):
        if hasattr(self, "_flow_var"):
            self._flow_var.set(text)

    def _on_show_agents(self):
        self.notebook.select(self._tab_agents)
        if getattr(self, "_ag_timeline", None) is None:
            self._ag_rebuild()

    def _ag_rebuild(self):
        frames = getattr(self, "_ag_frames", None)
        if frames is None:
            self._ag_load()
            return
        threading.Thread(target=self._ag_rebuild_thread, args=(frames,), daemon=True).start()

    def _ag_rebuild_thread(self, frames):
        try:
            timeline = build_rebalance_timeline(
                frames, self._portfolio, COIN_IDS,
                enabled=self._ag_enabled(), models=self._ensure_rl_models())
            self.root.after(0, self._ag_on_loaded, timeline)
        except Exception as e:
            self.root.after(0, self._ag_set_status, f"✗ {e}", C_DOWN)

    def _pf_run_stress(self):
        self._pf_stress_done = True
        results = run_stress_scenarios(method=self.var_method.get())
        self._pf_stress_results = results
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i:2d}. {r['name']}")
            lines.append(f"    {r['explanation']}")
            lines.append("")
        self._pf_set_stress("\n".join(lines))
        self._pf_set_status("Uruchomiono 20 scenariuszy stress-testowych.")

    def _opt_set_status(self, msg, color=None):
        if color is None:
            color = C_TEXT2
        self._opt_status.config(text=msg, fg=color)

    def _opt_set_text(self, s):
        self._opt_results.config(state="normal")
        self._opt_results.delete("1.0", tk.END)
        self._opt_results.insert("1.0", s)
        self._opt_results.config(state="disabled")

    def _opt_set_verify(self, message, tags="hdr"):
        self._opt_verify.config(state="normal")
        self._opt_verify.delete("1.0", tk.END)
        self._opt_verify.insert("1.0", message, tags)
        self._opt_verify.config(state="disabled")
        self._opt_verify_lbl.config(text="WERYFIKACJA OGRANICZEŃ", fg=C_TEXT3)

    def _opt_show_verify(self, report):
        text = self._opt_verify
        text.config(state="normal")
        text.delete("1.0", tk.END)
        text.insert(tk.END, f"Model: {report['source']}\n", "hdr")
        for c in report["checks"]:
            mark = "[OK]" if c["ok"] else "✗"
            text.insert(tk.END, f"{mark} {c['label']}: {c['detail']}\n",
                        "ok" if c["ok"] else "bad")
        text.config(state="disabled")
        passed = sum(1 for c in report["checks"] if c["ok"])
        total = len(report["checks"])
        self._opt_verify_lbl.config(
            text=f"WERYFIKACJA OGRANICZEŃ — {passed}/{total} OK",
            fg=C_UP if report["ok"] else C_DOWN,
        )

    # Zakładka: Portfel

    def _build_portfolio_tab(self):
        tab = self._tab_portfolio

        style = ttk.Style()
        style.theme_use('default')
        style.configure('Treeview', background=C_PANEL, fieldbackground=C_PANEL,
                        foreground=C_TEXT, borderwidth=0, rowheight=24)
        style.configure('Treeview.Heading', background=C_PANEL2, foreground=C_TEXT2,
                        font=FONT_UI_B, borderwidth=0, relief='flat')
        style.map('Treeview', background=[('selected', C_BORDER)],
                  foreground=[('selected', C_TEXT)])

        left = tk.Frame(tab, bg=C_BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        head = tk.Frame(left, bg=C_BG)
        head.pack(fill=tk.X, padx=16, pady=(14, 6))
        tk.Label(head, text="PORTFEL", bg=C_BG, fg=C_TEXT,
                 font=("Courier New", 12, "bold"), anchor="w").pack(side=tk.LEFT)
        self._btn(head, "  Edytuj pozycje…  ", self._opt_edit_holdings, side=tk.LEFT, padx=(14, 0))
        tk.Label(left, text="Wpisz własne ilości i ceny zakupu („Edytuj pozycje…”), "
                            "albo wypełnij portfel wynikiem optymalizacji z zakładki 1.",
                 bg=C_BG, fg=C_TEXT2, font=FONT_UI_S, anchor="w", justify="left",
                 wraplength=900).pack(fill=tk.X, padx=16, pady=(0, 8))

        cols = ("coin", "qty", "buy", "price", "value", "weight", "pnl")
        self._pf_tree = ttk.Treeview(left, columns=cols, show="headings", height=8)
        heads = {
            "coin":   ("Waluta",       "w", 110),
            "qty":    ("Ilość",        "e", 100),
            "buy":    ("Cena zakupu",  "e", 120),
            "price":  ("Cena teraz",   "e", 120),
            "value":  ("Wartość",      "e", 120),
            "weight": ("Waga",         "e", 80),
            "pnl":    ("P&L",          "e", 110),
        }
        for c in cols:
            label, anchor, w = heads[c]
            self._pf_tree.heading(c, text=label)
            self._pf_tree.column(c, width=w, anchor=anchor)
        self._pf_tree.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 10))

        stress_head = tk.Frame(left, bg=C_BG)
        stress_head.pack(fill=tk.X, padx=16, pady=(0, 4))
        tk.Label(stress_head, text="STRESS TESTY — 20 scenariuszy rynkowych", bg=C_BG, fg=C_TEXT,
                 font=("Courier New", 11, "bold"), anchor="w").pack(side=tk.LEFT)
        self._btn(stress_head, "  Uruchom ponownie  ", self._pf_run_stress,
                  side=tk.LEFT, padx=(12, 0))
        self._btn(stress_head, "  Eksportuj raport (.md)  ", self._pf_export_report,
                  side=tk.LEFT, padx=(8, 0))
        self._pf_stress = tk.Text(left, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 8),
                                  height=12, relief="flat", bd=4, wrap="word", state="disabled")
        self._pf_stress.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 14))
        self._pf_set_stress("Scenariusze policzą się po otwarciu zakładki "
                            "albo po kliknięciu „Uruchom ponownie”.")

        right = tk.Frame(tab, bg=C_PANEL2, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(1, 0))
        right.pack_propagate(False)

        tk.Label(right, text="PODSUMOWANIE", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 9, "bold"), anchor="w").pack(fill=tk.X, padx=16, pady=(16, 6))

        self._pf_summary_vars = {}
        for key, label in (("invested", "Zainwestowano"),
                           ("value", "Wartość bieżąca"),
                           ("pnl", "Zysk / strata")):
            row = tk.Frame(right, bg=C_PANEL2)
            row.pack(fill=tk.X, padx=16, pady=3)
            tk.Label(row, text=label, bg=C_PANEL2, fg=C_TEXT2, font=FONT_UI,
                     anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value="─")
            self._pf_summary_vars[key] = var
            tk.Label(row, textvariable=var, bg=C_PANEL2, fg=C_TEXT,
                     font=("Courier New", 11, "bold"), anchor="e").pack(side=tk.RIGHT)

        self._pf_updated = tk.Label(right, text="Ostatnia aktualizacja: —", bg=C_PANEL2,
                                    fg=C_TEXT3, font=FONT_UI_S, anchor="w")
        self._pf_updated.pack(fill=tk.X, padx=16, pady=(8, 0))

        self._btn(right, "  Odśwież ceny  ", self._pf_refresh,
                  fill=tk.X, padx=16, pady=(8, 6))

        self._btn(right, "  Rebalansuj wg agentów  ", self._pf_rebalance,
                  primary=True, fill=tk.X, padx=16, pady=(0, 6))

        self._pf_status = tk.Label(right, text="", bg=C_PANEL2, fg=C_TEXT2, font=FONT_UI_S,
                                   wraplength=320, justify="left", anchor="w")
        self._pf_status.pack(fill=tk.X, padx=16, pady=(4, 0))

        self._pf_rebal = tk.Text(right, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 9),
                                  height=12, relief="flat", bd=4, wrap="word", state="disabled")
        self._pf_rebal.pack(fill=tk.BOTH, expand=True, padx=16, pady=(8, 16))

        self._pf_refresh()

    PF_REFRESH_SEC = 60.0

    def _pf_is_stale(self):
        return time.monotonic() - getattr(self, "_pf_last_ok", 0.0) > self.PF_REFRESH_SEC

    def _pf_refresh(self):
        if getattr(self, "_pf_inflight", False):
            return
        self._pf_inflight = True
        self._pf_set_status("Pobieranie cen…")
        threading.Thread(target=self._pf_fetch_prices_thread, daemon=True).start()

    def _pf_fetch_prices_thread(self):
        try:
            if getattr(self, "_client", None) is None:
                self._client = CoinGecko()
            prices = self._client.get_current_prices(COIN_IDS)
            self.root.after(0, self._pf_on_prices, prices)
        except Exception as e:
            self.root.after(0, self._pf_on_error, f"✗ {e}")

    def _pf_on_error(self, msg):
        self._pf_inflight = False
        self._pf_set_status(msg, C_DOWN)

    def _pf_on_prices(self, prices):
        self._pf_inflight = False
        if not prices:
            self._pf_set_status("✗ Brak danych cenowych.", C_DOWN)
            return
        self._last_prices = prices
        snap = self._portfolio.snapshot(prices)
        self._pf_tree.delete(*self._pf_tree.get_children())
        for r in snap["rows"]:
            pnl_sign = "+" if r["pnl"] >= 0 else ""
            self._pf_tree.insert("", tk.END, values=(
                r["label"],
                f"{r['quantity']:g}",
                f"${r['buy_price']:,.2f}",
                f"${r['price']:,.2f}",
                f"${r['value']:,.2f}",
                f"{r['weight']*100:.1f}%",
                f"{pnl_sign}{r['pnl']:,.2f}",
            ))
        self._pf_summary_vars["invested"].set(f"${snap['total_invested']:,.2f}")
        self._pf_summary_vars["value"].set(f"${snap['total_value']:,.2f}")
        pnl, pct = snap["pnl"], snap["pnl_pct"]
        self._pf_summary_vars["pnl"].set(
            f"{'+' if pnl >= 0 else ''}{pnl:,.2f} ({'+' if pct >= 0 else ''}{pct:.2f}%)")
        self._pf_last_ok = time.monotonic()
        self._pf_updated.config(text=f"Ostatnia aktualizacja: {datetime.now():%H:%M:%S}")
        if snap["total_value"] <= 0:
            self._pf_set_status("Portfel pusty — kliknij „Edytuj pozycje…”, aby wpisać "
                                "własne, albo policz optymalizację w zakładce 1.", C_TEXT2)
        else:
            self._pf_set_status("Ceny odświeżone.")

    def _pf_rebalance(self):
        self._pf_set_status("Pobieranie danych do rebalancingu…")
        threading.Thread(target=self._pf_rebalance_thread, daemon=True).start()

    def _pf_rebalance_thread(self):
        try:
            if getattr(self, "_client", None) is None:
                self._client = CoinGecko()
            prices = self._client.get_current_prices(COIN_IDS)

            frames = getattr(self, "_ag_frames", None)
            if frames is None:
                frames = fetch_multi_asset_dataset(COIN_IDS, days=365, cache_dir="data_cache")

            vol = float(sum(float(frames[c]["volatility_21"].iloc[-1]) for c in COIN_IDS) / len(COIN_IDS))
            plan = rebalance_plan(
                self._portfolio, prices, vol, enabled=self._ag_enabled(),
                models=self._ensure_rl_models(), frames=frames)
            self.root.after(0, self._pf_on_rebalance, plan)
        except Exception as e:
            self.root.after(0, self._pf_set_status, f"✗ {e}", C_DOWN)

    def _pf_on_rebalance(self, plan):
        snap = plan["snapshot"]
        tw = plan["target_weights"]
        lines = []
        lines.append(f"Zmienność rynku: {plan['volatility']:.4f}")
        lines.append(f"Wartość portfela: ${snap['total_value']:,.2f}")
        lines.append("")
        lines.append("Wagi docelowe:")
        for i, h in enumerate(self._portfolio.holdings):
            lines.append(f"  {h.label:>4}  {tw[i]*100:5.1f}%")
        lines.append(f"  GOTÓWKA  {tw[-1]*100:5.1f}%")
        lines.append("")
        lines.append("Transakcje (brutto):")
        for t in plan["trades"]:
            sign = "+" if t["delta"] >= 0 else ""
            lines.append(f"  {t['action']:>7} {t['label']:>4}  {sign}${t['delta']:,.2f}")
        lines.append(f"  -> gotówka (brutto): ${plan['cash_target']:,.2f}")
        lines.append("")
        lines.append("Koszty rebalancingu:")
        lines.append(f"  Opłaty giełdowe (0.1%):  ${plan['total_fee']:,.2f}")
        lines.append(f"  Podatek od zysku (19%):  ${plan['total_tax']:,.2f}")
        lines.append(f"  RAZEM:                   ${plan['total_cost']:,.2f}")
        lines.append(f"  -> gotówka (netto):      ${plan['cash_target'] - plan['total_cost']:,.2f}")
        self._pf_set_rebal_text("\n".join(lines))
        self._pf_set_status("Plan rebalancingu wygenerowany.")

    def _pf_set_status(self, msg, color=None):
        if color is None:
            color = C_TEXT2
        self._pf_status.config(text=msg, fg=color)

    def _pf_set_rebal_text(self, s):
        self._pf_rebal.config(state="normal")
        self._pf_rebal.delete("1.0", tk.END)
        self._pf_rebal.insert("1.0", s)
        self._pf_rebal.config(state="disabled")

    def _pf_set_stress(self, s):
        self._pf_stress.config(state="normal")
        self._pf_stress.delete("1.0", tk.END)
        self._pf_stress.insert("1.0", s)
        self._pf_stress.config(state="disabled")

    def _pf_export_report(self):
        if getattr(self, "_report_busy", False):
            self._pf_set_status("Raport już się liczy — poczekaj na wynik.")
            return
        self._report_busy = True
        self._pf_set_status("Budowanie raportu — 20 scenariuszy z RL może potrwać "
                            "kilkadziesiąt sekund…")
        threading.Thread(target=self._pf_export_thread,
                         args=(self._opt_params_key(),), daemon=True).start()

    def _pf_export_thread(self, key):
        try:
            C, R, k, l, min_assets, method = key
            frames = self._opt_frames()
            params = getattr(self, "_opt_params", None) or build_params(
                frames, COIN_IDS, labels=LABELS)
            result = getattr(self, "_opt_result", None)
            if result is None:
                result = solve(params["q"], params["w"], params["r"], params["a"],
                               C, R, k, l, class_of=params["class_of"],
                               min_assets=min_assets, labels=params["labels"],
                               method=method)

            comparison = None
            if len(params["q"]) <= MAX_ENUM_N:
                ex = solve(params["q"], params["w"], params["r"], params["a"],
                           C, R, k, l, class_of=params["class_of"],
                           min_assets=min_assets, labels=params["labels"],
                           method="exhaustive")
                vn = solve(params["q"], params["w"], params["r"], params["a"],
                           C, R, k, l, class_of=params["class_of"],
                           min_assets=min_assets, labels=params["labels"],
                           method="vns")
                comparison = {"exhaustive": ex["robust"], "vns": vn["robust"]}

            stress = getattr(self, "_pf_stress_results", None)
            if not stress:
                stress = run_stress_scenarios(method=method)

            market = None
            rl_source = "fallback deterministyczny"
            runner = load_market_runner()
            if runner is not None:
                models = self._ensure_rl_models()
                if models is not None:
                    rl_source = "modele PPO"
                self.root.after(0, self._pf_set_status,
                                "Raport: scenariusze rynkowe (20) z RL…")
                market = runner.run_all(models)

            path = export_report(params=params, C=C, R_max=R, k=k, l=l,
                                 min_assets=min_assets, result=result,
                                 comparison=comparison, stress=stress,
                                 market=market, rl_source=rl_source)
            self.root.after(0, self._pf_on_report_done, path)
        except Exception as e:
            self.root.after(0, self._pf_on_report_error, f"✗ Raport: {e}")

    def _pf_on_report_done(self, path):
        self._report_busy = False
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(path)
        except Exception:
            pass
        self._pf_set_status(f"Raport zapisany:\n{path}\n(ścieżka w schowku)", C_UP)

    def _pf_on_report_error(self, msg):
        self._report_busy = False
        self._pf_set_status(msg, C_DOWN)

    # Zakładka: Agenci RL

    def _build_agents_tab(self):
        tab = self._tab_agents
        self._ag_timeline = None
        self._ag_idx = 0
        self._ag_playing = False

        head = tk.Frame(tab, bg=C_BG)
        head.pack(fill=tk.X, padx=16, pady=(14, 6))
        tk.Label(head, text="AGENCI RL — REBALANCING", bg=C_BG, fg=C_TEXT,
                 font=("Courier New", 12, "bold"), anchor="w").pack(anchor="w")
        tk.Label(head, text="Pesymista (więcej gotówki) · Realista · Optymista (więcej aktywów). "
                            "Finalną alokację waży zmienność rynku.",
                 bg=C_BG, fg=C_TEXT2, font=FONT_UI, anchor="w", justify="left").pack(anchor="w", pady=(2, 0))
        self._ag_mode_lbl = tk.Label(head, text="Tryb: wczytywanie…", bg=C_BG, fg=C_TEXT3,
                                     font=FONT_UI_S, anchor="w")
        self._ag_mode_lbl.pack(anchor="w", pady=(2, 0))

        left = tk.Frame(tab, bg=C_BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig_agents = plt.figure(figsize=(8, 5), dpi=96, facecolor=C_BG)
        self.ax_agents = self.fig_agents.add_subplot(111)
        self.canvas_agents = FigureCanvasTkAgg(self.fig_agents, master=left)
        self.canvas_agents.get_tk_widget().pack(fill=tk.BOTH, expand=True,
                                                padx=(16, 8), pady=(0, 8))

        tk.Label(left, text="PORÓWNANIE AGENTÓW — alokacja w bieżącym dniu",
                 bg=C_BG, fg=C_TEXT3, font=("Courier New", 8, "bold"),
                 anchor="w").pack(fill=tk.X, padx=(16, 8))

        ag_cols = ["agent"] + [LABELS[c] for c in COIN_IDS] + ["cash", "waga"]
        self._ag_table = ttk.Treeview(left, columns=ag_cols, show="headings", height=5)
        self._ag_table.heading("agent", text="Agent")
        self._ag_table.column("agent", width=92, anchor="w", stretch=False)
        for c in COIN_IDS:
            lbl = LABELS[c]
            self._ag_table.heading(lbl, text=lbl)
            self._ag_table.column(lbl, width=52, anchor="center", stretch=False)
        self._ag_table.heading("cash", text="Gotówka")
        self._ag_table.column("cash", width=62, anchor="center", stretch=False)
        self._ag_table.heading("waga", text="Waga")
        self._ag_table.column("waga", width=56, anchor="center", stretch=False)
        self._ag_table.tag_configure("final", background=C_BORDER, foreground=C_TEXT)
        self._ag_table.pack(fill=tk.X, padx=(16, 8), pady=(0, 16))

        right = tk.Frame(tab, bg=C_PANEL2, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(1, 0))
        right.pack_propagate(False)

        ctrl = tk.Frame(right, bg=C_PANEL2)
        ctrl.pack(fill=tk.X, padx=16, pady=(16, 6))
        for text, cmd in (("◀", self._ag_prev), ("▶", self._ag_next), ("▶▶", self._ag_play)):
            tk.Button(ctrl, text=text, command=cmd, width=5,
                      bg=C_BORDER, fg=C_TEXT, activebackground=C_PANEL,
                      activeforeground=C_HOVER_FG, font=FONT_MONO_B, relief="flat",
                      bd=0, cursor="hand2", pady=5).pack(side=tk.LEFT, padx=2)
        tk.Button(ctrl, text="⟳ Ponów", command=self._ag_load, width=8,
                  bg=C_BORDER, fg=C_TEXT, activebackground=C_PANEL,
                  activeforeground=C_HOVER_FG, font=FONT_MONO_B, relief="flat",
                  bd=0, cursor="hand2", pady=5).pack(side=tk.LEFT, padx=(12, 2))

        ag_sel = tk.Frame(right, bg=C_PANEL2)
        ag_sel.pack(fill=tk.X, padx=16, pady=(0, 8))
        tk.Label(ag_sel, text="AGENCI (włącz / wyłącz)", bg=C_PANEL2, fg=C_TEXT3,
                 font=("Courier New", 8, "bold"), anchor="w").pack(fill=tk.X)
        self._ag_vars = {}
        for name, label in (("pessimist", "Pesymista (więcej gotówki)"),
                            ("realist", "Realista (neutralny)"),
                            ("optimist", "Optymista (więcej aktywów)")):
            var = tk.BooleanVar(value=True)
            self._ag_vars[name] = var
            tk.Checkbutton(ag_sel, text=label, variable=var, command=self._ag_on_toggle,
                           bg=C_PANEL2, fg=C_TEXT, selectcolor=C_BG,
                           activebackground=C_PANEL2, activeforeground=C_TEXT,
                           font=FONT_UI, anchor="w", highlightthickness=0, bd=0
                           ).pack(anchor="w", pady=1)

        self._ag_info = tk.Text(right, bg=C_PANEL, fg=C_TEXT, font=("Courier New", 9),
                                height=24, relief="flat", bd=4, wrap="word", state="disabled")
        self._ag_info.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))

        self._ag_status = tk.Label(right, text="Pobieranie danych rynkowych…",
                                   bg=C_PANEL2, fg=C_TEXT2, font=FONT_UI_S,
                                   wraplength=340, justify="left", anchor="w")
        self._ag_status.pack(fill=tk.X, padx=16, pady=(0, 16))

        self._ag_load()

    def _ag_load(self):
        if getattr(self, "_ag_loading", False):
            return
        self._ag_loading = True
        self._ag_set_status("Pobieranie danych rynkowych…")
        threading.Thread(target=self._ag_fetch_thread, daemon=True).start()

    def _ag_fetch_thread(self):
        last_err = None
        try:
            time.sleep(1.5)
            for attempt in range(3):
                try:
                    frames = fetch_multi_asset_dataset(
                        COIN_IDS, days=365, cache_dir="data_cache",
                        progress=self._ag_progress)
                    self._ag_frames = frames
                    timeline = build_rebalance_timeline(
                        frames, self._portfolio, COIN_IDS,
                        enabled=self._ag_enabled(), models=self._ensure_rl_models())
                    self.root.after(0, self._ag_on_loaded, timeline)
                    return
                except Exception as e:
                    last_err = e
                    if attempt < 2:
                        time.sleep(8)
            self.root.after(0, self._ag_on_error, str(last_err))
        finally:
            self._ag_loading = False

    def _ag_progress(self, done, total, cid):
        lbl = LABELS.get(cid, cid)
        self.root.after(0, self._ag_set_status, f"Pobieranie danych {done}/{total}: {lbl}…")

    def _ensure_rl_models(self):
        lock = getattr(self, "_rl_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._rl_lock = lock
        with lock:
            if getattr(self, "_rl_models_loaded", False):
                return self._rl_models
            self._rl_models_loaded = True
            try:
                from .rl.agents import load_agents
                models = load_agents("models")
                expected = len(COIN_IDS) * 6 + (len(COIN_IDS) + 1)
                if models["realist"].observation_space.shape[0] != expected:
                    models = None
                self._rl_models = models
            except Exception:
                self._rl_models = None
        return self._rl_models

    def _ag_on_loaded(self, timeline):
        self._ag_timeline = timeline
        self._ag_idx = len(timeline) - 1
        src = "modele PPO" if self._rl_models is not None else "fallback deterministyczny"
        self._ag_mode_lbl.config(text=f"Tryb: {src}")
        self._ag_set_status(f"Załadowano {len(timeline)} dni ({src}).")
        self._ag_draw()

    def _ag_on_error(self, msg):
        self._ag_set_status(f"✗ {msg}  (kliknij ⟳ Ponów)", C_DOWN)

    def _ag_enabled(self):
        vars = getattr(self, "_ag_vars", None)
        if not vars:
            return None
        return {name: var.get() for name, var in vars.items()}

    def _ag_on_toggle(self):
        frames = getattr(self, "_ag_frames", None)
        if frames is None:
            return
        self._ag_timeline = build_rebalance_timeline(
            frames, self._portfolio, COIN_IDS, enabled=self._ag_enabled(),
            models=self._ensure_rl_models())
        self._ag_idx = min(self._ag_idx, len(self._ag_timeline) - 1)
        self._ag_draw()

    def _ag_draw(self):
        tl = self._ag_timeline
        if not tl:
            return
        ax = self.ax_agents
        ax.cla()
        ax.set_facecolor(C_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)
        ax.tick_params(colors=C_TEXT2, labelsize=8)
        ax.grid(True, color=C_GRID, lw=0.4, ls="--", alpha=0.7)

        dates = mdates.date2num([d["date"] for d in tl])
        n_assets = len(COIN_IDS)
        series = []
        labels = []
        for i in range(n_assets):
            series.append([d["weights"][i] for d in tl])
            labels.append(LABELS[COIN_IDS[i]])
        series.append([d["weights"][-1] for d in tl])
        labels.append("GOTÓWKA")

        colors = ["#f5a623", "#a78bfa", "#00c896", "#4a90d9", "#e05d5d",
                  "#5dd0e0", "#e0b05d", "#b05de0", "#6b7280"]
        ax.stackplot(dates, *series, labels=labels, colors=colors[:len(series)], alpha=0.92)
        ax.axvline(dates[self._ag_idx], color=C_HOVER_FG, lw=1, ls=":", alpha=0.7)

        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_title("Alokacja docelowa w czasie (rebalancing)", color=C_TEXT,
                     fontsize=10, loc="left", pad=6)
        ax.legend(fontsize=8, facecolor=C_PANEL2, edgecolor=C_BORDER, labelcolor=C_TEXT,
                  loc="upper left", ncol=3)

        self.canvas_agents.draw_idle()
        self._ag_update_table()
        self._ag_update_info()

    def _ag_update_table(self):
        tl = self._ag_timeline
        if not tl:
            return
        d = tl[self._ag_idx]
        aw = d["agent_weights"]
        bc = d["blend_coeffs"]
        self._ag_table.delete(*self._ag_table.get_children())
        for key, label in (("pessimist", "Pesymista"),
                           ("realist", "Realista"),
                           ("optimist", "Optymista")):
            w = aw[key]
            vals = [label] + [f"{x*100:.0f}%" for x in w[:-1]] + \
                   [f"{w[-1]*100:.0f}%"] + [f"{bc[key]:.2f}"]
            self._ag_table.insert("", tk.END, values=vals)
        final = d["weights"]
        vals = ["FINALNY"] + [f"{x*100:.0f}%" for x in final[:-1]] + \
               [f"{final[-1]*100:.0f}%"] + ["—"]
        self._ag_table.insert("", tk.END, values=vals, tags=("final",))

    def _ag_update_info(self):
        tl = self._ag_timeline
        if not tl:
            return
        d = tl[self._ag_idx]
        bc = d["blend_coeffs"]
        enabled = self._ag_enabled() or {}
        lines = []
        lines.append(f"Dzień: {d['date'].strftime('%d.%m.%Y')}")
        lines.append(f"Zmienność rynku: {d['volatility']:.4f}")
        lines.append("")
        lines.append("Współczynniki blendu (udział w finalnej alokacji):")
        for key, label in (("pessimist", "Pesymista"),
                           ("realist", "Realista"),
                           ("optimist", "Optymista")):
            state = "wł." if enabled.get(key, True) else "wył."
            lines.append(f"  {label:<11} {bc[key]:.2f}   ({state})")
        lines.append("")
        lines.append(f"Wartość portfela: ${d['total_value']:,.2f}")
        lines.append(f"Przenieś do gotówki (brutto): ${d['cash_target']:,.2f}")
        lines.append("")
        lines.append("Transakcje rebalancingu (do alokacji FINALNEJ):")
        for t in d["trades"]:
            sign = "+" if t["delta"] >= 0 else ""
            lines.append(f"  {t['action']:>7} {LABELS[t['coin']]:>4}  {sign}${abs(t['delta']):,.2f}")
        lines.append("")
        lines.append("Koszty rebalancingu:")
        lines.append(f"  Opłaty: ${d['total_fee']:,.2f}    Podatek: ${d['total_tax']:,.2f}")
        lines.append(f"  Razem:  ${d['total_cost']:,.2f}")
        self._ag_set_text("\n".join(lines))

    def _ag_prev(self):
        if self._ag_timeline and self._ag_idx > 0:
            self._ag_idx -= 1
            self._ag_draw()

    def _ag_next(self):
        if self._ag_timeline and self._ag_idx < len(self._ag_timeline) - 1:
            self._ag_idx += 1
            self._ag_draw()

    def _ag_play(self):
        if not self._ag_timeline:
            return
        self._ag_playing = not self._ag_playing
        if self._ag_playing:
            if self._ag_idx >= len(self._ag_timeline) - 1:
                self._ag_idx = 0
            self._ag_step_play()

    def _ag_step_play(self):
        if not getattr(self, "_ag_playing", False):
            return
        if self._ag_idx < len(self._ag_timeline) - 1:
            self._ag_idx += 1
            self._ag_draw()
            self.root.after(150, self._ag_step_play)
        else:
            self._ag_playing = False

    def _ag_set_status(self, msg, color=None):
        if color is None:
            color = C_TEXT2
        self._ag_status.config(text=msg, fg=color)

    def _ag_set_text(self, s):
        self._ag_info.config(state="normal")
        self._ag_info.delete("1.0", tk.END)
        self._ag_info.insert("1.0", s)
        self._ag_info.config(state="disabled")

    def _build_statusbar(self):
        bar = tk.Frame(self.root, bg=C_STATUSBAR, height=40)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        bar.pack_propagate(False)
        tk.Frame(self.root, bg=C_BORDER, height=1).pack(fill=tk.X, side=tk.BOTTOM)

        self._sel_var = tk.StringVar(value="Przeciągnij myszą po wykresie ceny, aby zaznaczyć zakres.")
        tk.Label(
            bar, textvariable=self._sel_var,
            bg=C_STATUSBAR, fg=C_TEXT2,
            font=FONT_MONO, anchor="w", padx=16,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Button(
            bar, text="  Kopiuj  ",
            bg=C_BORDER, fg=C_TEXT2,
            activebackground=C_PANEL, activeforeground=C_HOVER_FG,
            font=FONT_MONO_B, relief="flat", bd=0,
            cursor="hand2", padx=12,
            command=self._copy_selection,
        ).pack(side=tk.RIGHT, padx=12, pady=6)

        self._flow_var = tk.StringVar(value="Portfel: pusty")
        tk.Label(
            bar, textvariable=self._flow_var,
            bg=C_STATUSBAR, fg=C_TEXT3, font=FONT_UI_S, padx=10,
        ).pack(side=tk.RIGHT, padx=(0, 8))

    def _load_data(self, custom_from: datetime | None = None, custom_to: datetime | None = None):
        if self._loading:
            return
        self._loading = True
        self._set_status("Pobieranie danych…", color=C_TEXT2)
        threading.Thread(
            target=self._fetch_thread,
            args=(custom_from, custom_to),
            daemon=True,
        ).start()

    def _fetch_thread(self, custom_from, custom_to):
        coin_label = self._coin_var.get()
        coin_id    = COINS[coin_label]
        try:
            if custom_from and custom_to:
                df = self._client.get_history_range(coin_id, custom_from, custom_to)
                range_label = (
                    f"{custom_from.strftime('%d.%m.%Y')} – {custom_to.strftime('%d.%m.%Y')}"
                )
            else:
                days = RANGES[self._range_var.get()]
                df   = self._client.get_history(coin_id, days)
                range_label = self._range_var.get()

            df = add_indicators(df)
            self.root.after(0, self._on_data_ready, df, coin_label, range_label)
        except APIError as e:
            self.root.after(0, self._on_fetch_error, str(e))
        finally:
            self._loading = False

    def _on_data_ready(self, df: pd.DataFrame, coin_label: str, range_label: str):
        self._df = df.copy()

        if pd.api.types.is_numeric_dtype(self._df["timestamp"]):
            if self._df["timestamp"].max() > 1e11:
                self._df["timestamp"] = pd.to_datetime(self._df["timestamp"], unit="ms")
            else:
                self._df["timestamp"] = pd.to_datetime(self._df["timestamp"], unit="s")
        else:
            self._df["timestamp"] = pd.to_datetime(self._df["timestamp"])

        self._coin_label   = coin_label
        self._range_label  = range_label
        self._last_sub     = None
        self._last_t0      = None
        self._last_t1      = None

        s = compute_stats(self._df)
        self._update_header(coin_label, s)
        self._update_stats_sidebar(s)
        self._redraw_all()
        self._set_status(f"Załadowano {len(self._df):,} punktów danych.", color=C_TEXT2)

    def _on_fetch_error(self, msg: str):
        self._set_status(f"✗ {msg}", color=C_DOWN)

    def _update_header(self, coin_label: str, s):
        self._lbl_coin.config(text=coin_label)
        self._lbl_price.config(text=_fmt_price(s.close))
        sign = "▲" if s.is_up else "▼"
        col  = C_UP if s.is_up else C_DOWN
        self._lbl_change.config(
            text=f"{sign} {abs(s.change_pct):.2f}%  ({'+' if s.is_up else ''}{_fmt_price(s.change_abs)})",
            fg=col,
        )

    def _update_stats_sidebar(self, s):
        self._stats_vars["open"].set(_fmt_price(s.open))
        self._stats_vars["close"].set(_fmt_price(s.close))
        self._stats_vars["low"].set(_fmt_price(s.low))
        self._stats_vars["high"].set(_fmt_price(s.high))
        self._stats_vars["ma7"].set(_fmt_price(s.ma7))
        self._stats_vars["ma25"].set(_fmt_price(s.ma25))

        rsi_val = s.rsi
        rsi_str = f"{rsi_val:.1f}"
        if rsi_val >= 70:
            rsi_str += " (wykup.)"
        elif rsi_val <= 30:
            rsi_str += " (wyprz.)"
        self._stats_vars["rsi"].set(rsi_str)
        self._stats_vars["vol"].set(f"{s.volatility:.2f}%")
        self._stats_vars["avgvol"].set(_fmt_vol(s.avg_volume))
        self._stats_vars["mdd"].set(f"{s.mdd * 100:.2f}%")
        self._stats_vars["cvar"].set(f"{s.cvar * 100:.2f}%")
        self._stats_vars["sortino"].set(f"{s.sortino:.3f}")

    def _set_status(self, msg: str, color: str | None = None):
        if color is None:
            color = C_TEXT2
        self._lbl_status.config(text=msg, fg=color)

    def _redraw_all(self):
        if self._df is None:
            return
        df = self._df
        line_c = C_UP

        ax = self.ax_price
        ax.cla()
        ax.set_facecolor(C_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

        ax.fill_between(df["timestamp"], df["price"], alpha=0.08, color=line_c, zorder=1)
        ax.plot(df["timestamp"], df["price"],   color=line_c, lw=1.6, zorder=4, label="Cena")
        ax.plot(df["timestamp"], df["ma7"],     color=C_MA7,  lw=1.2, ls="--", zorder=3, label="MA 7")
        ax.plot(df["timestamp"], df["ma25"],    color=C_MA25, lw=1.2, ls="--", zorder=3, label="MA 25")
        ax.fill_between(df["timestamp"], df["bb_upper"], df["bb_lower"],
                        color=C_BB, alpha=0.06, zorder=2)
        ax.plot(df["timestamp"], df["bb_upper"], color=C_BB, lw=0.6, alpha=0.5, zorder=2)
        ax.plot(df["timestamp"], df["bb_lower"], color=C_BB, lw=0.6, alpha=0.5, zorder=2)

        _style_ax(ax, df)
        ax.set_title(
            f"{self._coin_label} / USD  —  {self._range_label}",
            color=C_TEXT, fontsize=10, loc="left", pad=6,
        )

        leg = ax.legend(
            fontsize=8, loc="upper left",
            facecolor=C_PANEL2, edgecolor=C_BORDER,
            labelcolor=C_TEXT, framealpha=0.9,
            handlelength=1.6, borderpad=0.6,
        )
        for line in leg.get_lines():
            line.set_linewidth(1.4)

        def on_select(xmin: float, xmax: float):
            if xmax - xmin < 1e-9:
                return
            t0 = mdates.num2date(xmin).replace(tzinfo=None)
            t1 = mdates.num2date(xmax).replace(tzinfo=None)
            sub = self._df[
                (self._df["timestamp"] >= t0) &
                (self._df["timestamp"] <= t1)
            ]
            if len(sub) < 2:
                return
            self._last_sub = sub
            self._last_t0  = t0
            self._last_t1  = t1
            self._draw_vlines(t0, t1)
            self._update_zoom(sub)
            self._update_sel_stats(sub, t0, t1)

        self.span = SpanSelector(
            ax, on_select,
            direction="horizontal",
            useblit=False,
            props=dict(facecolor=line_c, alpha=0.12, edgecolor="none"),
            interactive=True,
            drag_from_anywhere=True,
            button=[1],
        )

        ax = self.ax_vol
        ax.cla()
        ax.set_facecolor(C_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

        vol_colors = [C_UP if c >= o else C_DOWN
                      for o, c in zip(df["price"], df["price"].shift(-1).fillna(df["price"]))]

        bar_width = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (len(df) * 86400) * 0.9

        ax.bar(df["timestamp"], df["volume"], color=vol_colors, alpha=0.55, width=bar_width)
        _style_ax(ax, df)
        ax.yaxis.tick_right()
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_vol(v)))
        ax.text(0.005, 0.88, "WOLUMEN", transform=ax.transAxes,
                color=C_TEXT3, fontsize=7, fontfamily="Courier New")

        ax = self.ax_rsi
        ax.cla()
        ax.set_facecolor(C_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

        rsi = df["rsi"].copy()
        ax.plot(df["timestamp"], rsi, color="#c084fc", lw=1.2, zorder=3)
        ax.axhline(70, color=C_DOWN, lw=0.7, ls="--", alpha=0.6)
        ax.axhline(30, color=C_UP,   lw=0.7, ls="--", alpha=0.6)
        ax.fill_between(df["timestamp"], rsi, 70,
                        where=(rsi >= 70), color=C_DOWN, alpha=0.15)
        ax.fill_between(df["timestamp"], rsi, 30,
                        where=(rsi <= 30), color=C_UP, alpha=0.15)
        _style_ax(ax, df)
        ax.set_ylim(0, 100)
        ax.yaxis.tick_right()
        ax.yaxis.set_major_locator(mticker.FixedLocator([30, 70]))
        ax.text(0.005, 0.78, "RSI (14)", transform=ax.transAxes,
                color=C_TEXT3, fontsize=7, fontfamily="Courier New")

        ax.text(0.002, 0.28, "30", transform=ax.transAxes,
                color=C_UP, fontsize=7, fontfamily="Courier New", va="center")
        ax.text(0.002, 0.72, "70", transform=ax.transAxes,
                color=C_DOWN, fontsize=7, fontfamily="Courier New", va="center")

        self.ax_zoom.cla()
        self.ax_zoom.set_facecolor(C_PANEL)
        for spine in self.ax_zoom.spines.values():
            spine.set_edgecolor(C_BORDER)

        n   = len(df)
        cut = int(n * 0.75)
        sub = df.iloc[cut:]
        self._last_sub = sub
        self._last_t0  = df["timestamp"].iloc[cut]
        self._last_t1  = df["timestamp"].iloc[-1]
        self._update_zoom(sub)
        self._update_sel_stats(sub, self._last_t0, self._last_t1)

        x0 = mdates.date2num(self._last_t0)
        x1 = mdates.date2num(self._last_t1)
        self.span.extents = (x0, x1)
        self._draw_vlines(self._last_t0, self._last_t1)

        self.ax_price.set_xlim(df["timestamp"].iloc[0], df["timestamp"].iloc[-1])
        self.canvas.draw_idle()

    def _draw_vlines(self, t0, t1):
        for ln in self._vlines:
            try:
                ln.remove()
            except Exception:
                pass
        c = C_UP

        self._vlines = [
            self.ax_price.axvline(mdates.date2num(t0), color=c, lw=1.2, ls=":", alpha=0.7, zorder=5),
            self.ax_price.axvline(mdates.date2num(t1), color=c, lw=1.2, ls=":", alpha=0.7, zorder=5),
        ]

        self.canvas.draw_idle()

    def _update_zoom(self, sub: pd.DataFrame):
        ax = self.ax_zoom
        line_c = C_UP
        ax.cla()
        ax.set_facecolor(C_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

        if len(sub) < 2:
            ax.text(0.5, 0.5, "Zaznacz fragment powyżej",
                    ha="center", va="center", color=C_TEXT3,
                    transform=ax.transAxes, fontsize=9, fontfamily="Courier New")
            self.canvas.draw_idle()
            return

        ax.fill_between(sub["timestamp"], sub["price"], alpha=0.1, color=line_c)
        ax.plot(sub["timestamp"], sub["price"], color=line_c, lw=1.8, zorder=4)
        ax.plot(sub["timestamp"], sub["ma7"],   color=C_MA7,  lw=1.0, ls="--", alpha=0.8)
        ax.plot(sub["timestamp"], sub["ma25"],  color=C_MA25, lw=1.0, ls="--", alpha=0.8)

        pmin = float(sub["price"].min())
        pmax = float(sub["price"].max())
        pad  = max((pmax - pmin) * 0.06, abs(pmin) * 0.003 + 1e-9)
        ax.set_ylim(pmin - pad, pmax + pad)

        _style_ax(ax, sub)

        ax.set_title(
            f"Zaznaczony zakres — {len(sub)} punktów",
            color=line_c, fontsize=8, loc="left", pad=4,
        )
        self.canvas.draw_idle()

    def _update_sel_stats(self, sub: pd.DataFrame, t0=None, t1=None):
        if len(sub) < 2:
            self._sel_var.set("─")
            self._sel_raw = ""
            return
        p   = sub["price"]
        mn  = float(p.min())
        mx  = float(p.max())
        avg = float(p.mean())
        chg = (float(p.iloc[-1]) - float(p.iloc[0])) / float(p.iloc[0]) * 100

        rng_str = ""
        if t0 and t1:
            fmt = "%d.%m.%Y %H:%M"
            rng_str = f"  {t0.strftime(fmt)} → {t1.strftime(fmt)}"

        line = (
            f"min {_fmt_price(mn)}    max {_fmt_price(mx)}    "
            f"śr {_fmt_price(avg)}    zmiana {chg:+.2f}%"
            f"{rng_str}"
        )
        self._sel_var.set(line)
        raw_vals = [round(v, 4) for v in p.tolist()]
        self._sel_raw = f"{line}\n{raw_vals}"

    def _copy_selection(self):
        raw = getattr(self, "_sel_raw", "")
        if not raw:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(raw)
        old = self._sel_var.get()
        self._sel_var.set("Skopiowano do schowka.")
        self.root.after(1600, lambda: self._sel_var.set(old))

    def _on_coin_change(self):
        self._load_data()

    def _on_range_change(self):
        self._toggle_date_frame()
        if self._range_var.get() != "custom":
            self._load_data()

    def _on_custom_range(self):
        try:
            df_   = datetime.strptime(self._date_from.get().strip(), "%Y-%m-%d")
            dt_   = datetime.strptime(self._date_to.get().strip(),   "%Y-%m-%d")
            dt_   = dt_.replace(hour=23, minute=59, second=59)
        except ValueError:
            self._set_status("✗ Nieprawidłowy format daty (RRRR-MM-DD).", color=C_DOWN)
            return
        if df_ >= dt_:
            self._set_status("✗ Data 'Od' musi być wcześniejsza niż 'Do'.", color=C_DOWN)
            return
        self._load_data(custom_from=df_, custom_to=dt_)

    def _toggle_date_frame(self):
        if self._range_var.get() == "custom":
            self._date_frame.pack(fill=tk.X, padx=14, pady=(4, 0))
        else:
            self._date_frame.pack_forget()

    def _on_close(self):
        plt.close("all")
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def show_charts(df: pd.DataFrame, coin_label: str, range_label: str) -> None:
    app = App.__new__(App)
    app._client   = None
    app._df       = add_indicators(df)

    if pd.api.types.is_numeric_dtype(app._df["timestamp"]):
        if app._df["timestamp"].max() > 1e11:
            app._df["timestamp"] = pd.to_datetime(app._df["timestamp"], unit="ms")
        else:
            app._df["timestamp"] = pd.to_datetime(app._df["timestamp"], unit="s")
    else:
        app._df["timestamp"] = pd.to_datetime(app._df["timestamp"])

    app._loading  = False
    app._portfolio = Portfolio()
    app._last_sub = None
    app._last_t0  = None
    app._last_t1  = None
    app._vlines   = []
    app._coin_label  = coin_label
    app._range_label = range_label

    app._build_root()
    app._build_sidebar()
    app._build_charts_area()
    app._build_opt_tab()
    app._build_portfolio_tab()
    app._build_agents_tab()
    app._build_statusbar()

    s = compute_stats(app._df)
    app._update_header(coin_label, s)
    app._update_stats_sidebar(s)
    app._redraw_all()
    app.root.mainloop()