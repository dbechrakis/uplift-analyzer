import json
import re
from pathlib import Path


def test_the_opening_of_the_page_quotes_the_full_data_results():
    html = Path("demo/index.html").read_text(encoding="utf-8")
    data = json.loads(Path("demo/data.json").read_text(encoding="utf-8"))
    raw = data["full_data"]["unadjusted"]["visit"]["ate"]
    adjusted = data["full_data"]["adjusted"]["visit"]["adjusted_ate"]
    lead = re.search(r'<p class="lead">(.*?)</p>', html, flags=re.S).group(1)
    assert f"{data['full_rows'] / 1e6:.2f} million users" in lead
    assert f"+{raw * 100:.2f} points" in lead
    assert f"<strong>+{adjusted * 100:.2f}</strong>" in lead
    assert "a quarter fewer" in html and 0.23 < 1 - adjusted / raw < 0.27


def test_the_page_opens_on_the_outcome_its_selector_shows():
    html = Path("demo/index.html").read_text(encoding="utf-8")
    first = re.search(r'<select id="outcome"><option value="(\w+)"', html).group(1)
    script = Path("demo/app.js").read_text(encoding="utf-8")
    start = re.search(r'\boutcome = "(\w+)"', script).group(1)
    assert first == start == "visit"


def test_the_profit_section_counts_purchases_for_every_outcome():
    script = Path("demo/app.js").read_text(encoding="utf-8")
    body = script.split("function renderPolicy")[1].split("\n  }\n")[0]
    assert "D.outcomes.conversion" in body
    assert "o()" not in body
