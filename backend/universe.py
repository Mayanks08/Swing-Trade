"""Eligible Indian equity universe (static metadata for the engine).

Index membership flags drive the "NIFTY 200: YES/NO" style eligibility gates.
Prices are NOT stored here; the data provider generates live/historical series.
"""

SECTORS = [
    "Banks",
    "IT",
    "Auto",
    "Pharma",
    "FMCG",
    "Energy",
    "Metals",
    "Infra",
    "Financials",
    "Consumer",
]

# (symbol, name, sector, tier)  tier: 50 / 100 / 200 / 500
_RAW = [
    ("RELIANCE", "Reliance Industries", "Energy", 50),
    ("TCS", "Tata Consultancy Services", "IT", 50),
    ("HDFCBANK", "HDFC Bank", "Banks", 50),
    ("ICICIBANK", "ICICI Bank", "Banks", 50),
    ("INFY", "Infosys", "IT", 50),
    ("HINDUNILVR", "Hindustan Unilever", "FMCG", 50),
    ("ITC", "ITC Ltd", "FMCG", 50),
    ("SBIN", "State Bank of India", "Banks", 50),
    ("BHARTIARTL", "Bharti Airtel", "Infra", 50),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Banks", 50),
    ("LT", "Larsen & Toubro", "Infra", 50),
    ("AXISBANK", "Axis Bank", "Banks", 50),
    ("MARUTI", "Maruti Suzuki", "Auto", 50),
    ("SUNPHARMA", "Sun Pharma", "Pharma", 50),
    ("TITAN", "Titan Company", "Consumer", 50),
    ("TATAMOTORS", "Tata Motors", "Auto", 50),
    ("TATASTEEL", "Tata Steel", "Metals", 50),
    ("ASIANPAINT", "Asian Paints", "Consumer", 50),
    ("BAJFINANCE", "Bajaj Finance", "Financials", 50),
    ("NTPC", "NTPC Ltd", "Energy", 50),
    ("POWERGRID", "Power Grid Corp", "Energy", 50),
    ("ULTRACEMCO", "UltraTech Cement", "Infra", 50),
    ("WIPRO", "Wipro", "IT", 100),
    ("HCLTECH", "HCL Technologies", "IT", 50),
    ("TECHM", "Tech Mahindra", "IT", 100),
    ("ADANIENT", "Adani Enterprises", "Metals", 50),
    ("ADANIPORTS", "Adani Ports", "Infra", 50),
    ("JSWSTEEL", "JSW Steel", "Metals", 100),
    ("HINDALCO", "Hindalco Industries", "Metals", 100),
    ("COALINDIA", "Coal India", "Energy", 100),
    ("ONGC", "Oil & Natural Gas Corp", "Energy", 100),
    ("DRREDDY", "Dr Reddy's Labs", "Pharma", 100),
    ("CIPLA", "Cipla", "Pharma", 100),
    ("DIVISLAB", "Divi's Laboratories", "Pharma", 100),
    ("NESTLEIND", "Nestle India", "FMCG", 100),
    ("BRITANNIA", "Britannia Industries", "FMCG", 100),
    ("DABUR", "Dabur India", "FMCG", 200),
    ("EICHERMOT", "Eicher Motors", "Auto", 100),
    ("BAJAJ-AUTO", "Bajaj Auto", "Auto", 100),
    ("HEROMOTOCO", "Hero MotoCorp", "Auto", 100),
    ("M&M", "Mahindra & Mahindra", "Auto", 50),
    ("INDUSINDBK", "IndusInd Bank", "Banks", 100),
    ("BANKBARODA", "Bank of Baroda", "Banks", 200),
    ("PNB", "Punjab National Bank", "Banks", 200),
    ("SBICARD", "SBI Cards", "Financials", 200),
    ("CHOLAFIN", "Cholamandalam Finance", "Financials", 200),
    ("TRENT", "Trent Ltd", "Consumer", 100),
    ("DMART", "Avenue Supermarts", "Consumer", 100),
    ("PERSISTENT", "Persistent Systems", "IT", 200),
    ("LTIM", "LTIMindtree", "IT", 100),
    ("VEDL", "Vedanta", "Metals", 200),
    ("GAIL", "GAIL India", "Energy", 200),
    ("IRCTC", "IRCTC", "Consumer", 200),
    ("ZOMATO", "Zomato", "Consumer", 100),
]

UNIVERSE = []
for sym, name, sector, tier in _RAW:
    indices = []
    if tier <= 50:
        indices = ["NIFTY50", "NIFTY100", "NIFTY200", "NIFTY500"]
    elif tier <= 100:
        indices = ["NIFTY100", "NIFTY200", "NIFTY500"]
    elif tier <= 200:
        indices = ["NIFTY200", "NIFTY500"]
    else:
        indices = ["NIFTY500"]
    UNIVERSE.append(
        {
            "symbol": sym,
            "name": name,
            "sector": sector,
            "tier": tier,
            "indices": indices,
            "in_nifty200": "NIFTY200" in indices,
        }
    )

UNIVERSE_MAP = {u["symbol"]: u for u in UNIVERSE}
NIFTY50 = [u["symbol"] for u in UNIVERSE if "NIFTY50" in u["indices"]]
