#!/usr/bin/env python3
"""
main.py
LinkedIn Job Trend Analysis (works on saved HTML or CSV)
Outputs:
  - outputs/jobs_cleaned.csv
  - outputs/skill_by_city.csv
  - outputs/skill_role_matrix.xlsx
  - outputs/skill_heatmap.png
Usage examples:
  python main.py --html sample_jobs.html --outdir outputs --topn 10
  python main.py --csv jobs.csv --outdir outputs --topn 10
"""

import os
import re
import argparse
import logging
import ast
from bs4 import BeautifulSoup
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- CONFIG ----------------
COMMON_SKILLS = [
    "python","sql","excel","tableau","power bi","aws","azure","machine learning",
    "deep learning","java","javascript","r","spark","hadoop","docker","kubernetes",
    "communication","leadership","sales","marketing","cloud","nlp","pandas","numpy",
    "react","node"
]

# ---------------- HELPERS ----------------
def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def ensure_outdir(outdir):
    os.makedirs(outdir, exist_ok=True)

def find_with_selectors(card, selectors):
    """Try multiple CSS selectors / tags and return the first non-empty text."""
    for sel in selectors:
        try:
            node = card.select_one(sel)
            if node:
                txt = node.get_text(strip=True)
                if txt:
                    return txt
        except Exception:
            pass
        # fallback to simple tag/class find
        try:
            node = card.find(sel)
            if node:
                txt = node.get_text(strip=True)
                if txt:
                    return txt
        except Exception:
            pass
    return None

# ---------------- PARSERS ----------------
def parse_html_file(html_path):
    """Parse a saved LinkedIn search-results HTML file into a list of job dicts."""
    logging.info("Loading HTML file: %s", html_path)
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    # Try common job-card selectors (LinkedIn structure changes over time)
    possible_card_selectors = [
        "div.job-card-container", "li.result-card", "div.result-card",
        "div.job-result-card", "div.job-card-list__entity", "div.jobs-search-results__list-item"
    ]

    cards = []
    for sel in possible_card_selectors:
        found = soup.select(sel)
        if found:
            cards = found
            logging.info("Using selector '%s' — found %d cards", sel, len(found))
            break

    if not cards:
        cards = soup.find_all("div", class_=re.compile("job|result|card", re.I))
        logging.info("Fallback found %d candidate divs", len(cards))

    jobs = []
    for card in cards:
        title = find_with_selectors(card, ["h3","h2",".job-card-list__title",".result-card__title"])
        location = find_with_selectors(card, [".job-card-list__location","span.job-location",".result-card__meta"])
        # find nodes that look like skill tags
        skill_nodes = card.find_all(class_=re.compile("skill|tag|keyword|pill", re.I))
        skills = [n.get_text(strip=True) for n in skill_nodes] if skill_nodes else []

        raw_text = card.get_text(" ", strip=True)
        if not skills:
            # fallback: search raw text for common skill keywords
            lowered = raw_text.lower()
            skills = [sk for sk in COMMON_SKILLS if re.search(r"\b" + re.escape(sk) + r"\b", lowered)]

        if title or location or skills:
            jobs.append({
                "title": title or None,
                "location": location or None,
                "skills": skills,
                "raw_text": raw_text
            })

    logging.info("Parsed %d job records from HTML", len(jobs))
    return jobs

def load_csv_file(csv_path):
    """Load CSV that has at least 'title' & 'location'. 'skills' may be comma-separated or JSON-like."""
    logging.info("Loading CSV: %s", csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if 'skills' in df.columns:
        def parse_sk(s):
            if pd.isna(s): return []
            if isinstance(s, list): return s
            s = str(s).strip()
            # if it looks like a list, parse safely
            if s.startswith('[') and s.endswith(']'):
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, (list, tuple)):
                        return [str(p).strip() for p in parsed]
                except Exception:
                    pass
            # split on commas/semicolons/pipes
            parts = re.split(r"[;,]\s*|\|", s)
            return [p.strip() for p in parts if p.strip()]
        df['skills'] = df['skills'].apply(parse_sk)
    else:
        df['skills'] = [[] for _ in range(len(df))]

    jobs = []
    for _, row in df.iterrows():
        jobs.append({
            "title": row.get('title', None),
            "location": row.get('location', None),
            "skills": row.get('skills', []),
            "raw_text": None
        })
    logging.info("Loaded %d records from CSV", len(jobs))
    return jobs

# ---------------- CLEAN & ANALYSIS ----------------
def normalize_skill(s):
    if not s: return None
    s = s.lower().strip()
    s = re.sub(r'[^\w\s+]', '', s)  # remove punctuation
    return s

def jobs_to_dataframe(jobs):
    """Turn list-of-dicts into exploded dataframe (one skill per row) and clean text."""
    df = pd.DataFrame(jobs)
    if df.empty:
        return pd.DataFrame(columns=['title','location','skills','raw_text'])
    df['skills'] = df['skills'].apply(lambda s: s if isinstance(s, (list, tuple)) else ([] if pd.isna(s) else [s]))
    df = df.explode('skills', ignore_index=True)
    df['skills'] = df['skills'].fillna('').astype(str).apply(normalize_skill)
    df = df[df['skills'].str.strip() != ""].copy()
    df['location'] = df['location'].fillna('Unknown').str.strip()
    df['title'] = df['title'].fillna('Unknown Title').str.strip()
    return df

def top_n_skills_by_city(df, n=10):
    counts = df.groupby(['location','skills']).size().reset_index(name='count')
    topn = counts.groupby('location').apply(lambda g: g.sort_values('count', ascending=False).head(n)).reset_index(drop=True)
    return topn

def plot_heatmap(pivot, out_png):
    if pivot.empty:
        logging.warning("Pivot table empty — skipping heatmap.")
        return
    plt.figure(figsize=(12, max(4, pivot.shape[0]*0.5)))
    sns.heatmap(pivot, annot=True, fmt=".0f", linewidths=.5, cbar_kws={'label': 'count'})
    plt.title("Top skills by city (top N per city)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    logging.info("Saved heatmap: %s", out_png)

def create_skill_role_matrix(df, out_xlsx):
    matrix = pd.crosstab(df['title'], df['skills'])
    matrix.to_excel(out_xlsx, engine='openpyxl')
    logging.info("Saved skill-role matrix: %s", out_xlsx)
    return matrix

# ---------------- MAIN ----------------
def main(args):
    setup_logging()
    ensure_outdir(args.outdir)

    if args.html:
        jobs = parse_html_file(args.html)
    elif args.csv:
        jobs = load_csv_file(args.csv)
    else:
        logging.error("No input provided. Use --html or --csv")
        return

    df = jobs_to_dataframe(jobs)
    if df.empty:
        logging.warning("No skills extracted. Check input file and selectors.")
        return

    cleaned_out = os.path.join(args.outdir, "jobs_cleaned.csv")
    df.to_csv(cleaned_out, index=False)
    logging.info("Saved cleaned jobs: %s", cleaned_out)

    top10 = top_n_skills_by_city(df, n=args.topn)
    pivot = top10.pivot(index="skills", columns="location", values="count").fillna(0)
    pivot_out = os.path.join(args.outdir, "skill_by_city.csv")
    pivot.to_csv(pivot_out)
    logging.info("Saved skill_by_city: %s", pivot_out)

    heatmap_png = os.path.join(args.outdir, "skill_heatmap.png")
    plot_heatmap(pivot, heatmap_png)

    matrix_out = os.path.join(args.outdir, "skill_role_matrix.xlsx")
    create_skill_role_matrix(df, matrix_out)

    logging.info("All done. Outputs are in: %s", args.outdir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LinkedIn Job Trend Analysis")
    parser.add_argument("--html", help="Path to saved HTML file (preferred over live scraping).")
    parser.add_argument("--csv", help="Path to CSV dataset with columns title, location, skills.")
    parser.add_argument("--outdir", default="outputs", help="Output directory")
    parser.add_argument("--topn", type=int, default=10, help="Top N skills per city")
    args = parser.parse_args()
    main(args)
