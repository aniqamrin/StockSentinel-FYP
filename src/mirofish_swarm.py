"""
StockSentinel v2 — MiroFish-Inspired Multi-Agent Market Swarm Engine
--------------------------------------------------------------------
Adapts the 5-stage MiroFish swarm intelligence prediction paradigm
(github.com/666ghj/MiroFish) to financial market microstructure & AAPL
next-day forecasting on top of StockSentinel's Dual-Head LSTM + ProsusAI
FinBERT backbone:

  Stage 1: Seed Extraction & Entity/Catalyst Knowledge Graph (GraphRAG-lite)
  Stage 2: Heterogeneous Agent Swarm Instantiation (60+ agents, 6 Wall Street
           & retail archetypes on a scale-free Barabasi-Albert social graph)
  Stage 3: Parallel Multi-Round Debate & Order-Flow Simulation
  Stage 4: "God's-Eye" Mid-Simulation Breaking Shock Injection (scored live
           with ProsusAI/finbert to trigger real-time regime tipping points)
  Stage 5: Emergent Swarm Consensus, Polarization Index & Bloomberg Wire Report

Academic Note:
  Lives on experimental branch `feature/mirofish-market-swarm` so `main`
  remains 100% bit-for-bit identical to the submitted UiTM FYP thesis.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# 1980s Bloomberg Terminal Palette (strictly matching src/dashboard.py)
# ---------------------------------------------------------------------------
BB_BLACK = "#000000"
BB_PANEL = "#0a0a0a"
BB_GRID = "#1f1f1f"
BB_BORDER = "#2e2e2e"
BB_AMBER = "#ff9900"
BB_GREEN = "#00e676"
BB_RED = "#ff3333"
BB_CYAN = "#38bdf8"
BB_WHITE = "#f2f2f2"
BB_MUTED = "#8c8c8c"
BB_BLUE = "#0b2a5b"
BB_MONO = "'IBM Plex Mono', 'Consolas', 'Courier New', monospace"

# ---------------------------------------------------------------------------
# Preset "God's-Eye" Mid-Simulation Shocks for Viva Demonstrations
# ---------------------------------------------------------------------------
SHOCK_PRESETS = {
    "NONE (Baseline Swarm)": "",
    "TARIFF SHOCK (-)": (
        "BREAKING: US announces 25% emergency tariff on imported smartphones and Asian electronics assembly; "
        "Apple supply chain faces immediate margin compression."
    ),
    "BUYBACK + AI DEAL (+)": (
        "BREAKING: Apple unveils $120B share repurchase expansion and landmark enterprise AI cloud partnership; "
        "Wall Street desks rush to upgrade AAPL price targets."
    ),
    "DOJ ANTITRUST (-)": (
        "BREAKING: US Department of Justice files sweeping App Store antitrust injunction threatening Apple "
        "Services recurring revenue growth."
    ),
    "EARNINGS BLOWOUT (+)": (
        "BREAKING: Apple crushes quarterly EPS and Services margin consensus; Tim Cook guides next-quarter "
        "gross margin above 47% on record iPhone upgrade cycle."
    ),
}

# ---------------------------------------------------------------------------
# Stage 1: Entity / Catalyst Ontology Rules (GraphRAG-Lite)
# ---------------------------------------------------------------------------
CATALYST_ONTOLOGY: dict[str, dict[str, Any]] = {
    "EARNINGS & MARGINS": {
        "keywords": ["earnings", "eps", "revenue", "margin", "profit", "guidance", "quarter", "q1", "q2", "q3", "q4", "beats", "miss", "buyback", "repurchase"],
        "role": "FUNDAMENTAL",
        "angle": 0.0,
    },
    "IPHONE & HARDWARE": {
        "keywords": ["iphone", "mac", "ipad", "wearable", "hardware", "upgrade", "shipments", "sales", "launch", "smartphone", "unit"],
        "role": "PRODUCT",
        "angle": 0.78,
    },
    "AI & SILICON": {
        "keywords": ["ai", "artificial intelligence", "chip", "silicon", "m4", "m5", "neural", "llm", "cloud", "wwdc", "openai", "gemini", "siri"],
        "role": "GROWTH",
        "angle": 1.57,
    },
    "SERVICES & APP STORE": {
        "keywords": ["services", "app store", "subscription", "icloud", "pay", "ecosystem", "recurring", "streaming"],
        "role": "MOAT",
        "angle": 2.35,
    },
    "SUPPLY CHAIN & ASIA": {
        "keywords": ["supply chain", "china", "foxconn", "taiwan", "tariff", "factory", "assembly", "shortage", "export", "import", "asia"],
        "role": "RISK",
        "angle": 3.14,
    },
    "REGULATORY & DOJ": {
        "keywords": ["antitrust", "doj", "eu", "regulator", "lawsuit", "fine", "probe", "injunction", "ban", "dma", "sec"],
        "role": "POLICY",
        "angle": 3.92,
    },
    "MACRO & FED RATES": {
        "keywords": ["fed", "rate", "inflation", "recession", "yield", "treasury", "macro", "gdp", "cpi", "dollar", "tariff"],
        "role": "MACRO",
        "angle": 4.71,
    },
    "ANALYST & FLOW": {
        "keywords": ["analyst", "upgrade", "downgrade", "target", "wall street", "institutional", "hedge", "options", "short", "bull", "bear"],
        "role": "FLOW",
        "angle": 5.50,
    },
}

# ---------------------------------------------------------------------------
# Stage 2: 6 Heterogeneous Market Agent Archetypes
# ---------------------------------------------------------------------------
ARCHETYPE_SPECS: list[dict[str, Any]] = [
    {
        "name": "INSTITUTIONAL_FUND",
        "label": "Inst. Value Funds",
        "share": 0.16,
        "capital": 3.2,
        "memory": 0.72,
        "tech_w": 0.25,
        "news_w": 0.45,
        "social_w": 0.12,
        "contrarian": 0.05,
        "noise": 0.05,
        "color": "#38bdf8",
        "focus": ["EARNINGS & MARGINS", "SERVICES & APP STORE", "MACRO & FED RATES"],
    },
    {
        "name": "QUANT_MOMENTUM",
        "label": "Quant Momentum Algos",
        "share": 0.18,
        "capital": 2.4,
        "memory": 0.50,
        "tech_w": 0.75,
        "news_w": 0.25,
        "social_w": 0.22,
        "contrarian": 0.00,
        "noise": 0.06,
        "color": "#ff9900",
        "focus": ["ANALYST & FLOW", "IPHONE & HARDWARE"],
    },
    {
        "name": "EVENT_HEDGE_FUND",
        "label": "Event Hedge Funds",
        "share": 0.16,
        "capital": 2.6,
        "memory": 0.42,
        "tech_w": 0.25,
        "news_w": 0.85,
        "social_w": 0.20,
        "contrarian": 0.02,
        "noise": 0.07,
        "color": "#00e676",
        "focus": ["EARNINGS & MARGINS", "AI & SILICON", "REGULATORY & DOJ", "SUPPLY CHAIN & ASIA"],
    },
    {
        "name": "RETAIL_SOCIAL",
        "label": "Retail Swarm (X/Reddit)",
        "share": 0.24,
        "capital": 0.8,
        "memory": 0.35,
        "tech_w": 0.18,
        "news_w": 0.55,
        "social_w": 0.78,
        "contrarian": -0.05,
        "noise": 0.14,
        "color": "#f472b6",
        "focus": ["AI & SILICON", "IPHONE & HARDWARE", "ANALYST & FLOW"],
    },
    {
        "name": "OPTIONS_DESK",
        "label": "Options / Vol Desks",
        "share": 0.14,
        "capital": 2.0,
        "memory": 0.58,
        "tech_w": 0.42,
        "news_w": 0.35,
        "social_w": 0.18,
        "contrarian": 0.22,
        "noise": 0.05,
        "color": "#eab308",
        "focus": ["ANALYST & FLOW", "MACRO & FED RATES"],
    },
    {
        "name": "MACRO_SHORT",
        "label": "Macro Short-Sellers",
        "share": 0.12,
        "capital": 1.8,
        "memory": 0.62,
        "tech_w": 0.20,
        "news_w": 0.62,
        "social_w": 0.14,
        "contrarian": 0.30,
        "noise": 0.06,
        "color": "#ff3333",
        "focus": ["SUPPLY CHAIN & ASIA", "REGULATORY & DOJ", "MACRO & FED RATES"],
    },
]


@dataclass
class MarketAgent:
    agent_id: int
    handle: str
    archetype: str
    label: str
    color: str
    capital_weight: float
    memory_weight: float
    tech_sensitivity: float
    news_sensitivity: float
    social_contagion: float
    contrarian_bias: float
    noise_scale: float
    conviction: float = 0.0
    neighbors: list[int] = field(default_factory=list)
    history: list[float] = field(default_factory=list)


def extract_knowledge_graph(
    headlines: list[str],
    headline_scores: list[float],
    lstm_ret_pct: float,
    lstm_prob_up: float,
    shock_text: str = "",
    shock_score: float = 0.0,
) -> dict[str, Any]:
    """
    Stage 1 (MiroFish Ontology & GraphRAG-Lite):
    Extract active market catalyst nodes, weighted edges, and sentiment tension
    around the central AAPL US EQUITY entity.
    """
    nodes: list[dict[str, Any]] = [
        {
            "id": "AAPL US EQUITY",
            "role": "CORE",
            "x": 0.0,
            "y": 0.0,
            "polarity": float(np.mean(headline_scores)) if headline_scores else 0.0,
            "strength": 1.0,
            "mentions": max(1, len(headlines)),
        },
        {
            "id": "LSTM TECHNICALS",
            "role": "QUANT",
            "x": -0.52,
            "y": 0.56,
            "polarity": float(np.tanh(lstm_ret_pct * 1.4 + (lstm_prob_up - 0.5) * 2.0)),
            "strength": 0.85,
            "mentions": 60,
        },
        {
            "id": "FINBERT WIRE",
            "role": "NLP",
            "x": 0.52,
            "y": 0.56,
            "polarity": float(np.mean(headline_scores)) if headline_scores else 0.0,
            "strength": 0.90,
            "mentions": max(1, len(headlines)),
        },
    ]

    edges: list[dict[str, Any]] = [
        {"src": "LSTM TECHNICALS", "dst": "AAPL US EQUITY", "weight": 0.9, "polarity": nodes[1]["polarity"]},
        {"src": "FINBERT WIRE", "dst": "AAPL US EQUITY", "weight": 0.95, "polarity": nodes[2]["polarity"]},
    ]

    all_items = list(zip(headlines, headline_scores))
    if shock_text.strip():
        all_items.append((shock_text.strip(), shock_score))

    active_catalysts: list[str] = []
    for cname, spec in CATALYST_ONTOLOGY.items():
        matched_scores: list[float] = []
        for txt, sc in all_items:
            low = txt.lower()
            if any(kw in low for kw in spec["keywords"]):
                matched_scores.append(float(sc))
        if matched_scores:
            active_catalysts.append(cname)
            pol = float(np.mean(matched_scores))
            r = 1.05
            ang = spec["angle"]
            nodes.append(
                {
                    "id": cname,
                    "role": spec["role"],
                    "x": round(r * math.cos(ang), 3),
                    "y": round(r * math.sin(ang) * 0.85 - 0.12, 3),
                    "polarity": pol,
                    "strength": min(1.0, 0.45 + 0.18 * len(matched_scores)),
                    "mentions": len(matched_scores),
                }
            )
            edges.append({"src": cname, "dst": "AAPL US EQUITY", "weight": 0.65, "polarity": pol})
            edges.append({"src": "FINBERT WIRE", "dst": cname, "weight": 0.45, "polarity": pol})

    # Ensure at least 3 catalyst nodes appear even for terse headlines
    if len(active_catalysts) < 3:
        defaults = ["EARNINGS & MARGINS", "ANALYST & FLOW", "MACRO & FED RATES"]
        base_pol = float(np.mean(headline_scores)) if headline_scores else 0.0
        for cname in defaults:
            if cname not in active_catalysts:
                spec = CATALYST_ONTOLOGY[cname]
                ang = spec["angle"]
                nodes.append(
                    {
                        "id": cname,
                        "role": spec["role"],
                        "x": round(1.05 * math.cos(ang), 3),
                        "y": round(1.05 * math.sin(ang) * 0.85 - 0.12, 3),
                        "polarity": base_pol * 0.6,
                        "strength": 0.45,
                        "mentions": 1,
                    }
                )
                edges.append({"src": cname, "dst": "AAPL US EQUITY", "weight": 0.4, "polarity": base_pol * 0.6})
                active_catalysts.append(cname)

    if shock_text.strip():
        nodes.append(
            {
                "id": "GOD'S-EYE SHOCK",
                "role": "SHOCK",
                "x": 0.0,
                "y": -1.12,
                "polarity": float(shock_score),
                "strength": 1.0,
                "mentions": 1,
            }
        )
        edges.append({"src": "GOD'S-EYE SHOCK", "dst": "AAPL US EQUITY", "weight": 1.0, "polarity": float(shock_score)})
        edges.append({"src": "GOD'S-EYE SHOCK", "dst": "FINBERT WIRE", "weight": 0.85, "polarity": float(shock_score)})

    return {"nodes": nodes, "edges": edges, "active_catalysts": active_catalysts}


def _build_barabasi_albert_edges(n_agents: int, m_attach: int, rng: np.random.Generator) -> list[list[int]]:
    """Build a lightweight scale-free social interaction graph (no networkx required)."""
    adj: list[list[int]] = [[] for _ in range(n_agents)]
    m0 = min(max(3, m_attach + 1), n_agents)
    for i in range(m0):
        for j in range(i + 1, m0):
            adj[i].append(j)
            adj[j].append(i)

    degrees = np.array([len(adj[i]) for i in range(n_agents)], dtype=np.float64)
    for new_node in range(m0, n_agents):
        existing = np.arange(new_node)
        probs = degrees[:new_node] + 1.0
        probs = probs / probs.sum()
        k = min(m_attach, new_node)
        targets = rng.choice(existing, size=k, replace=False, p=probs)
        for t in targets:
            t_int = int(t)
            adj[new_node].append(t_int)
            adj[t_int].append(new_node)
            degrees[new_node] += 1.0
            degrees[t_int] += 1.0
    return adj


def spawn_market_swarm(n_agents: int, seed: int = 42) -> list[MarketAgent]:
    """Stage 2: Spawn N heterogeneous trading/social agents wired on a scale-free graph."""
    rng = np.random.default_rng(seed)
    n_agents = int(np.clip(n_agents, 24, 150))

    counts = [max(2, int(round(spec["share"] * n_agents))) for spec in ARCHETYPE_SPECS]
    while sum(counts) < n_agents:
        counts[3] += 1  # add retail social
    while sum(counts) > n_agents:
        idx_max = int(np.argmax(counts))
        counts[idx_max] -= 1

    agents: list[MarketAgent] = []
    aid = 0
    for spec, cnt in zip(ARCHETYPE_SPECS, counts):
        for k in range(cnt):
            cap = float(spec["capital"] * rng.uniform(0.75, 1.35))
            # Top agents per desk act as institutional/social whales
            if k == 0:
                cap *= 1.45
            agents.append(
                MarketAgent(
                    agent_id=aid,
                    handle=f"{spec['name'][:5]}_{aid:02d}",
                    archetype=spec["name"],
                    label=spec["label"],
                    color=spec["color"],
                    capital_weight=cap,
                    memory_weight=float(np.clip(spec["memory"] + rng.normal(0, 0.05), 0.2, 0.9)),
                    tech_sensitivity=float(np.clip(spec["tech_w"] + rng.normal(0, 0.06), 0.05, 0.95)),
                    news_sensitivity=float(np.clip(spec["news_w"] + rng.normal(0, 0.06), 0.05, 0.95)),
                    social_contagion=float(np.clip(spec["social_w"] + rng.normal(0, 0.07), 0.05, 0.92)),
                    contrarian_bias=float(spec["contrarian"] + rng.normal(0, 0.03)),
                    noise_scale=float(spec["noise"]),
                    conviction=float(rng.normal(0.0, 0.10)),
                )
            )
            aid += 1

    adj = _build_barabasi_albert_edges(len(agents), m_attach=3, rng=rng)
    for i, ag in enumerate(agents):
        ag.neighbors = adj[i]
    return agents


def _compose_agent_post(
    agent: MarketAgent,
    round_idx: int,
    delta_c: float,
    catalyst: str,
    is_shock_round: bool,
    shock_score: float,
) -> str:
    stance = "BUY/ACCUMULATE" if agent.conviction > 0.15 else ("SELL/HEDGE" if agent.conviction < -0.15 else "HOLD/NEUTRAL")
    if is_shock_round:
        if shock_score < -0.15:
            verb = "repricing downside tail risk" if agent.conviction < 0 else "absorbing panic liquidity"
        elif shock_score > 0.15:
            verb = "chasing upside breakout" if agent.conviction > 0 else "fading euphoria via hedges"
        else:
            verb = "re-evaluating shock neutrality"
        return f"[SHOCK REACTION] {verb} on {catalyst} -> {stance} (Δ={delta_c:+.2f})"

    templates = {
        "INSTITUTIONAL_FUND": {
            "BUY/ACCUMULATE": f"Fundamental check on {catalyst} supports multi-quarter AAPL accumulation.",
            "SELL/HEDGE": f"Trimming AAPL overweight; {catalyst} threatens forward margin multiple.",
            "HOLD/NEUTRAL": f"Holding core AAPL allocation pending clearer confirmation on {catalyst}.",
        },
        "QUANT_MOMENTUM": {
            "BUY/ACCUMULATE": f"Dual-Head LSTM return signal + swarm momentum aligned LONG on {catalyst}.",
            "SELL/HEDGE": f"Systematic risk-off trigger: negative velocity across {catalyst} factor.",
            "HOLD/NEUTRAL": f"Signal-to-noise below execution band; flat tactical book.",
        },
        "EVENT_HEDGE_FUND": {
            "BUY/ACCUMULATE": f"FinBERT polarity skew bullish on {catalyst}; adding tactical call spread.",
            "SELL/HEDGE": f"Negative news tape on {catalyst}; opening short delta against index.",
            "HOLD/NEUTRAL": f"Event tape mixed; waiting for institutional follow-through.",
        },
        "RETAIL_SOCIAL": {
            "BUY/ACCUMULATE": f"Feed sentiment exploding bullish on {catalyst} — retail inflow accelerating!",
            "SELL/HEDGE": f"Bearish thread contagion on {catalyst}; retail sentiment flipping defensive.",
            "HOLD/NEUTRAL": f"Social tape split between dip-buyers and skeptics on {catalyst}.",
        },
        "OPTIONS_DESK": {
            "BUY/ACCUMULATE": f"Call skew firming on {catalyst}; dealers hedging upside gamma.",
            "SELL/HEDGE": f"Rising swarm dispersion; widening put skew & hedging downside tail.",
            "HOLD/NEUTRAL": f"Implied vol balanced; pinning near anchor close.",
        },
        "MACRO_SHORT": {
            "BUY/ACCUMULATE": f"Covering short leg — bullish consensus on {catalyst} overpowering fade.",
            "SELL/HEDGE": f"Fading crowded longs; {catalyst} risk remains underpriced by consensus.",
            "HOLD/NEUTRAL": f"Maintaining modest hedge; watching for narrative exhaustion.",
        },
    }
    return templates.get(agent.archetype, {}).get(stance, f"Updating AAPL view on {catalyst} -> {stance}.")


def run_mirofish_simulation(
    today_price: float,
    hybrid_pred_price: float,
    baseline_pred_price: float,
    lstm_ret_pct: float,
    lstm_prob_up: float,
    headlines: list[str],
    headline_scores: list[float],
    shock_text: str = "",
    shock_score: float = 0.0,
    shock_round: int = 5,
    n_agents: int = 60,
    n_rounds: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Stages 1–5 End-to-End MiroFish Market Swarm Simulation for AAPL.
    Returns trajectories, archetype matrix, knowledge graph, wire transcript,
    and emergent Swarm Consensus Price Target.
    """
    rng = np.random.default_rng(seed)
    n_rounds = int(np.clip(n_rounds, 4, 20))
    shock_round = int(np.clip(shock_round, 2, n_rounds))
    has_shock = bool(shock_text.strip())

    # Stage 1: Knowledge Graph
    kg = extract_knowledge_graph(
        headlines=headlines,
        headline_scores=headline_scores,
        lstm_ret_pct=lstm_ret_pct,
        lstm_prob_up=lstm_prob_up,
        shock_text=shock_text,
        shock_score=shock_score,
    )
    primary_catalyst = kg["active_catalysts"][0] if kg["active_catalysts"] else "EARNINGS & MARGINS"

    # Stage 2: Spawn Swarm
    agents = spawn_market_swarm(n_agents=n_agents, seed=seed)

    # Normalise base signals into [-1, +1]
    tech_signal = float(np.tanh(lstm_ret_pct * 1.25 + (lstm_prob_up - 0.5) * 2.2))
    base_news_signal = float(np.mean(headline_scores)) if headline_scores else 0.0

    round_records: list[dict[str, Any]] = []
    archetype_history: dict[str, list[float]] = {spec["name"]: [] for spec in ARCHETYPE_SPECS}
    transcript_rows: list[dict[str, Any]] = []

    tipping_round: int | None = None
    prev_weighted_sign: int = 0

    # Stage 3 & 4: Parallel Multi-Round Simulation + Dynamic Shock Injection
    for r in range(1, n_rounds + 1):
        is_shock_now = has_shock and (r == shock_round)
        if has_shock and r >= shock_round:
            # Breaking shock supersedes stale seed headlines with realistic persistence
            decay = math.exp(-0.07 * (r - shock_round))
            active_news = float(np.clip(shock_score * (0.85 + 0.35 * decay) + 0.12 * base_news_signal * (1.0 - decay), -1.0, 1.0))
            active_tech = float(np.clip(tech_signal * 0.35 + shock_score * 0.45 * decay, -1.0, 1.0))
        else:
            active_news = base_news_signal
            active_tech = tech_signal

        prev_conv = np.array([ag.conviction for ag in agents], dtype=np.float64)
        global_mean = float(np.mean(prev_conv))
        global_std = float(np.std(prev_conv))

        deltas = np.zeros(len(agents), dtype=np.float64)
        for i, ag in enumerate(agents):
            if ag.neighbors:
                neigh_weights = np.array([agents[j].capital_weight for j in ag.neighbors], dtype=np.float64)
                neigh_conv = np.array([prev_conv[j] for j in ag.neighbors], dtype=np.float64)
                social_pull = float(np.dot(neigh_weights, neigh_conv) / (neigh_weights.sum() + 1e-9))
            else:
                social_pull = global_mean

            # Contrarian & options-desk dispersion damping
            contrarian_term = -ag.contrarian_bias * global_mean
            if ag.archetype == "OPTIONS_DESK":
                contrarian_term -= 0.25 * global_std * np.sign(global_mean)

            # Target belief for this round
            raw_drive = (
                ag.tech_sensitivity * active_tech
                + ag.news_sensitivity * active_news
                + ag.social_contagion * social_pull
                + contrarian_term
                + float(rng.normal(0.0, ag.noise_scale))
            )
            # Breaking shock temporarily lowers memory inertia as desks reprice rapidly
            mem = ag.memory_weight * (0.35 if is_shock_now else (0.70 if (has_shock and r == shock_round + 1) else 1.0))
            new_c = float(np.tanh(mem * ag.conviction + (1.0 - mem) * raw_drive * 1.50))
            deltas[i] = new_c - ag.conviction
            ag.conviction = new_c
            ag.history.append(new_c)

        # Round-level emergent metrics
        convs = np.array([ag.conviction for ag in agents], dtype=np.float64)
        caps = np.array([ag.capital_weight for ag in agents], dtype=np.float64)
        cap_consensus = float(np.dot(caps, convs) / (caps.sum() + 1e-9))
        equal_consensus = float(np.mean(convs))
        polarization = float(np.std(convs))
        bull_pct = float((convs > 0.10).mean() * 100.0)
        bear_pct = float((convs < -0.10).mean() * 100.0)
        neutral_pct = max(0.0, 100.0 - bull_pct - bear_pct)

        # Emergent Swarm Price Target: bounded microstructure alpha around LSTM+FinBERT anchor
        # Calibrated so full swarm shift moves price realistically within ±1.2% of anchor
        swarm_extra_ret_pct = float(np.clip(cap_consensus * 0.85, -1.25, 1.25))
        swarm_price = float(hybrid_pred_price * math.exp(swarm_extra_ret_pct / 100.0))

        cur_sign = 1 if cap_consensus >= 0 else -1
        if r > 1 and cur_sign != prev_weighted_sign and tipping_round is None:
            tipping_round = r
        prev_weighted_sign = cur_sign

        round_records.append(
            {
                "round": r,
                "cap_consensus": round(cap_consensus, 4),
                "equal_consensus": round(equal_consensus, 4),
                "polarization": round(polarization, 4),
                "bull_pct": round(bull_pct, 1),
                "bear_pct": round(bear_pct, 1),
                "neutral_pct": round(neutral_pct, 1),
                "swarm_price": round(swarm_price, 2),
                "shock_injected": is_shock_now,
            }
        )

        # Archetype means
        for spec in ARCHETYPE_SPECS:
            aname = spec["name"]
            vals = [ag.conviction for ag in agents if ag.archetype == aname]
            archetype_history[aname].append(float(np.mean(vals)) if vals else 0.0)

        # Log top-3 most activated agents this round into Bloomberg Swarm Wire
        top_idx = np.argsort(np.abs(deltas))[::-1][:3]
        for idx in top_idx:
            ag = agents[int(idx)]
            cat = kg["active_catalysts"][(r + int(idx)) % len(kg["active_catalysts"])] if kg["active_catalysts"] else primary_catalyst
            post = _compose_agent_post(ag, r, float(deltas[int(idx)]), cat, is_shock_now, shock_score)
            transcript_rows.append(
                {
                    "ROUND": f"R{r:02d}",
                    "AGENT": ag.handle,
                    "DESK / ARCHETYPE": ag.label,
                    "CONVICTION": round(ag.conviction, 3),
                    "ACTION": "BUY" if ag.conviction > 0.15 else ("SELL" if ag.conviction < -0.15 else "HOLD"),
                    "SWARM WIRE DISPATCH": post,
                }
            )

    rounds_df = pd.DataFrame(round_records)
    transcript_df = pd.DataFrame(transcript_rows)

    final_row = round_records[-1]
    final_consensus = final_row["cap_consensus"]
    final_pol = final_row["polarization"]
    final_price = final_row["swarm_price"]
    swarm_alpha_usd = final_price - hybrid_pred_price
    total_move_pct = (final_price / today_price - 1.0) * 100.0 if today_price > 0 else 0.0

    if final_pol < 0.22:
        pol_regime = "HIGH CONSENSUS"
    elif final_pol < 0.40:
        pol_regime = "MODERATE DISPERSION"
    else:
        pol_regime = "POLARIZED / REGIME CONFLICT"

    if final_consensus > 0.12:
        verdict = "SWARM BULLISH // ACCUMULATE"
    elif final_consensus < -0.12:
        verdict = "SWARM BEARISH // RISK-OFF"
    else:
        verdict = "SWARM NEUTRAL // TWO-SIDED FLOW"

    return {
        "today_price": today_price,
        "hybrid_pred_price": hybrid_pred_price,
        "baseline_pred_price": baseline_pred_price,
        "swarm_price": final_price,
        "swarm_alpha_usd": swarm_alpha_usd,
        "total_move_pct": total_move_pct,
        "final_consensus": final_consensus,
        "final_polarization": final_pol,
        "polarization_regime": pol_regime,
        "verdict": verdict,
        "tipping_round": tipping_round,
        "shock_round": shock_round if has_shock else None,
        "shock_score": shock_score if has_shock else 0.0,
        "n_agents": len(agents),
        "n_rounds": n_rounds,
        "bull_pct": final_row["bull_pct"],
        "bear_pct": final_row["bear_pct"],
        "neutral_pct": final_row["neutral_pct"],
        "rounds_df": rounds_df,
        "archetype_history": archetype_history,
        "transcript_df": transcript_df,
        "knowledge_graph": kg,
    }


# ---------------------------------------------------------------------------
# Stage 5: 1980s Bloomberg Terminal Visualizations (Plotly + HTML Report)
# ---------------------------------------------------------------------------
def make_knowledge_graph_figure(kg: dict[str, Any]) -> go.Figure:
    nodes = kg["nodes"]
    edges = kg["edges"]
    node_map = {n["id"]: n for n in nodes}

    fig = go.Figure()

    # Draw edges grouped by polarity color
    for e in edges:
        if e["src"] not in node_map or e["dst"] not in node_map:
            continue
        s, d = node_map[e["src"]], node_map[e["dst"]]
        pol = e["polarity"]
        e_clr = BB_GREEN if pol > 0.12 else (BB_RED if pol < -0.12 else BB_AMBER)
        fig.add_trace(
            go.Scatter(
                x=[s["x"], d["x"], None],
                y=[s["y"], d["y"], None],
                mode="lines",
                line=dict(color=e_clr, width=1.2 + 1.8 * e["weight"], dash="solid" if e["weight"] > 0.6 else "dot"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    # Draw nodes
    xs, ys, texts, hovers, colors, sizes = [], [], [], [], [], []
    for n in nodes:
        xs.append(n["x"])
        ys.append(n["y"])
        pol = n["polarity"]
        role = n["role"]
        if role == "CORE":
            clr, sz = BB_AMBER, 30
        elif role == "SHOCK":
            clr, sz = BB_RED if pol < 0 else BB_GREEN, 26
        elif role in ("QUANT", "NLP"):
            clr, sz = BB_CYAN, 22
        else:
            clr = BB_GREEN if pol > 0.12 else (BB_RED if pol < -0.12 else "#d4a34a")
            sz = 18 + 8 * n["strength"]
        colors.append(clr)
        sizes.append(sz)
        texts.append(f"{n['id']}<br>({pol:+.2f})")
        hovers.append(
            f"<b>{n['id']}</b><br>ROLE: {role}<br>POLARITY: {pol:+.3f}<br>SIGNALS: {n['mentions']}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(color=BB_WHITE, width=1.4), symbol="square"),
            text=texts,
            textposition="top center",
            textfont=dict(family=BB_MONO, size=9.5, color=BB_WHITE),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text="STAGE 1: MIROFISH SEED ENTITY & CATALYST KNOWLEDGE GRAPH", font=dict(family=BB_MONO, size=11.5, color=BB_AMBER)),
        paper_bgcolor=BB_BLACK,
        plot_bgcolor=BB_PANEL,
        height=370,
        margin=dict(l=14, r=14, t=40, b=14),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.45]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.42, 1.18]),
    )
    return fig


def make_swarm_trajectory_figure(sim: dict[str, Any]) -> go.Figure:
    df = sim["rounds_df"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.56, 0.44],
        subplot_titles=(
            "EMERGENT SWARM CONSENSUS PRICE vs. LSTM+FINBERT ANCHOR (USD)",
            "CAPITAL-WEIGHTED CONVICTION [-1, +1] & POLARIZATION INDEX",
        ),
    )

    # Row 1: Price trajectory
    fig.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["swarm_price"],
            mode="lines+markers",
            name="MIROFISH SWARM TARGET",
            line=dict(color=BB_AMBER, width=2.5),
            marker=dict(size=7, symbol="square", color=BB_AMBER),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=sim["hybrid_pred_price"],
        line_dash="dash",
        line_color=BB_CYAN,
        line_width=1.4,
        annotation_text=f"LSTM+FINBERT ${sim['hybrid_pred_price']:.2f}",
        annotation_font=dict(family=BB_MONO, size=9.5, color=BB_CYAN),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=sim["today_price"],
        line_dash="dot",
        line_color=BB_MUTED,
        line_width=1.1,
        annotation_text=f"CLOSE ${sim['today_price']:.2f}",
        annotation_position="bottom right",
        annotation_font=dict(family=BB_MONO, size=9, color=BB_MUTED),
        row=1,
        col=1,
    )

    # Row 2: Conviction + Polarization
    bar_colors = [BB_GREEN if v >= 0 else BB_RED for v in df["cap_consensus"]]
    fig.add_trace(
        go.Bar(
            x=df["round"],
            y=df["cap_consensus"],
            name="SWARM CONVICTION",
            marker_color=bar_colors,
            opacity=0.85,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["polarization"],
            mode="lines+markers",
            name="POLARIZATION (STD)",
            line=dict(color=BB_WHITE, width=1.8, dash="dot"),
            marker=dict(size=5, color=BB_WHITE),
        ),
        row=2,
        col=1,
    )

    # Shock vertical marker
    if sim["shock_round"] is not None:
        for r_idx in (1, 2):
            fig.add_vline(
                x=sim["shock_round"],
                line_color=BB_RED if sim["shock_score"] < 0 else BB_GREEN,
                line_width=2.0,
                line_dash="dash",
                row=r_idx,
                col=1,
            )
        fig.add_annotation(
            x=sim["shock_round"],
            y=float(df["swarm_price"].max()),
            text=f"GOD'S-EYE SHOCK (R{sim['shock_round']}: {sim['shock_score']:+.2f})",
            showarrow=True,
            arrowhead=2,
            arrowcolor=BB_RED if sim["shock_score"] < 0 else BB_GREEN,
            font=dict(family=BB_MONO, size=9.5, color=BB_WHITE),
            bgcolor=BB_BLUE,
            bordercolor=BB_AMBER,
            row=1,
            col=1,
        )

    fig.update_layout(
        paper_bgcolor=BB_BLACK,
        plot_bgcolor=BB_PANEL,
        height=430,
        margin=dict(l=16, r=52, t=38, b=28),
        font=dict(family=BB_MONO, size=10, color=BB_WHITE),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)", font=dict(size=9.5)),
    )
    fig.update_yaxes(side="right", gridcolor=BB_GRID, zerolinecolor=BB_BORDER)
    fig.update_xaxes(gridcolor=BB_GRID, title_text="SIMULATION ROUND", row=2, col=1)
    for ann in fig.layout.annotations:
        if "EMERGENT" in ann.text or "CAPITAL-WEIGHTED" in ann.text:
            ann.font = dict(family=BB_MONO, size=10.5, color=BB_AMBER)
    return fig


def make_archetype_heatmap_figure(sim: dict[str, Any]) -> go.Figure:
    hist = sim["archetype_history"]
    rounds = [f"R{r:02d}" for r in range(1, sim["n_rounds"] + 1)]
    labels = [spec["label"] for spec in ARCHETYPE_SPECS]
    z = [hist[spec["name"]] for spec in ARCHETYPE_SPECS]
    text_vals = [[f"{v:+.2f}" for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=rounds,
            y=labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(family=BB_MONO, size=9.5, color=BB_WHITE),
            colorscale=[[0.0, "#b91c1c"], [0.5, "#171717"], [1.0, "#15803d"]],
            zmin=-0.9,
            zmax=0.9,
            showscale=True,
            colorbar=dict(
                title=dict(text="CONV", font=dict(family=BB_MONO, size=9, color=BB_AMBER)),
                tickfont=dict(family=BB_MONO, size=9, color=BB_MUTED),
                thickness=10,
            ),
        )
    )
    fig.update_layout(
        title=dict(text="STAGE 3: MARKET DESK / ARCHETYPE CONVICTION HEATMAP BY ROUND", font=dict(family=BB_MONO, size=11, color=BB_AMBER)),
        paper_bgcolor=BB_BLACK,
        plot_bgcolor=BB_PANEL,
        height=310,
        margin=dict(l=155, r=24, t=38, b=28),
        font=dict(family=BB_MONO, size=10, color=BB_WHITE),
        xaxis=dict(gridcolor=BB_GRID),
        yaxis=dict(autorange="reversed", gridcolor=BB_GRID),
    )
    return fig


def render_swarm_report_html(sim: dict[str, Any]) -> str:
    verdict_clr = BB_GREEN if "BULLISH" in sim["verdict"] else (BB_RED if "BEARISH" in sim["verdict"] else BB_AMBER)
    alpha_clr = BB_GREEN if sim["swarm_alpha_usd"] >= 0 else BB_RED
    tip_str = f"ROUND {sim['tipping_round']}" if sim["tipping_round"] else "NO REGIME FLIP"
    shock_str = (
        f"INJECTED @ R{sim['shock_round']} (FinBERT {sim['shock_score']:+.2f})"
        if sim["shock_round"]
        else "NONE (PURE SEED PROPAGATION)"
    )

    return f"""
    <div style="background:#000000;border:1px solid #ff9900;padding:12px 14px;font-family:{BB_MONO};">
      <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #2e2e2e;padding-bottom:8px;margin-bottom:10px;">
        <div>
          <span style="background:#0b2a5b;color:#ff9900;padding:2px 8px;font-weight:700;font-size:11px;border:1px solid #ff9900;">MIROFISH SWARM CONSENSUS &lt;SWARM&gt;</span>
          <span style="color:#8c8c8c;font-size:11px;margin-left:8px;">{sim['n_agents']} AUTONOMOUS AGENTS × {sim['n_rounds']} ROUNDS</span>
        </div>
        <div style="color:{verdict_clr};font-weight:700;font-size:13px;letter-spacing:0.6px;">{sim['verdict']}</div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px;">
        <div style="background:#0a0a0a;border:1px solid #ff9900;padding:8px 10px;">
          <div style="font-size:10px;color:#8c8c8c;">SWARM TARGET (T+1)</div>
          <div style="font-size:22px;font-weight:700;color:#ff9900;">${sim['swarm_price']:.2f}</div>
          <div style="font-size:10px;color:{alpha_clr};">SWARM ALPHA: {sim['swarm_alpha_usd']:+.2f} vs LSTM</div>
        </div>
        <div style="background:#0a0a0a;border:1px solid #2e2e2e;padding:8px 10px;">
          <div style="font-size:10px;color:#8c8c8c;">LSTM+FINBERT ANCHOR</div>
          <div style="font-size:22px;font-weight:700;color:#38bdf8;">${sim['hybrid_pred_price']:.2f}</div>
          <div style="font-size:10px;color:#8c8c8c;">BASE LSTM: ${sim['baseline_pred_price']:.2f}</div>
        </div>
        <div style="background:#0a0a0a;border:1px solid #2e2e2e;padding:8px 10px;">
          <div style="font-size:10px;color:#8c8c8c;">NET ORDER FLOW</div>
          <div style="font-size:22px;font-weight:700;color:{verdict_clr};">{sim['final_consensus']:+.3f}</div>
          <div style="font-size:10px;color:#f2f2f2;">BULL {sim['bull_pct']:.0f}% | BEAR {sim['bear_pct']:.0f}%</div>
        </div>
        <div style="background:#0a0a0a;border:1px solid #2e2e2e;padding:8px 10px;">
          <div style="font-size:10px;color:#8c8c8c;">POLARIZATION / TIPPING</div>
          <div style="font-size:14px;font-weight:700;color:#f2f2f2;margin-top:4px;">{sim['polarization_regime']}</div>
          <div style="font-size:10px;color:#ff9900;margin-top:4px;">STD {sim['final_polarization']:.3f} | {tip_str}</div>
        </div>
      </div>

      <div style="font-size:10.5px;color:#bdbdbd;border-top:1px solid #1f1f1f;padding-top:6px;display:flex;justify-content:space-between;">
        <span><b>GOD'S-EYE SHOCK:</b> {shock_str}</span>
        <span><b>BRANCH:</b> feature/mirofish-market-swarm (EXPERIMENTAL EXTENSION)</span>
      </div>
    </div>
    """
