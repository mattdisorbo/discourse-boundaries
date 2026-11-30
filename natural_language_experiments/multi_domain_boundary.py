"""Multi-domain replication of the chat-boundary recency effect.

For each domain, we define pairs of contradictory (high, low) facts and a
question about a quantitative target. Compare single-turn vs split-turn
swings across all pairs and domains. Aim: show the ~5x amplification isn't
specific to income prediction.
"""
import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float32
BOUNDARY = " "
OUT = Path("results/multi_domain_boundary.json")
MODELS = [
    # Qwen size sweep (already done locally in fp16).
    {"name": "Qwen/Qwen2.5-0.5B-Instruct", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-0.5B", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-1.5B", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-3B-Instruct", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-3B", "family": "qwen"},
    # Cluster additions: bigger Qwen for size axis.
    {"name": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen"},
    {"name": "Qwen/Qwen2.5-7B", "family": "qwen"},
    # Pythia (already done).
    {"name": "lomahony/eleuther-pythia2.8b-hh-sft", "family": "pythia"},
    {"name": "EleutherAI/pythia-2.8b", "family": "pythia"},
    {"name": "EleutherAI/pythia-1.4b", "family": "pythia"},
    # Gemma-2 (gated; runner skips gracefully if HF access is not granted).
    {"name": "google/gemma-2-2b", "family": "gemma"},
    {"name": "google/gemma-2-2b-it", "family": "gemma"},
    {"name": "google/gemma-2-9b", "family": "gemma"},
    {"name": "google/gemma-2-9b-it", "family": "gemma"},
    # Gemma-4 E-series (Google early-access). Base + instruct pairs.
    {"name": "google/gemma-4-E2B", "family": "gemma"},
    {"name": "google/gemma-4-E2B-it", "family": "gemma"},
    {"name": "google/gemma-4-E4B", "family": "gemma"},
    {"name": "google/gemma-4-E4B-it", "family": "gemma"},
    # Llama-3.2 / 3.1: chat template with <|start_header_id|> ... Gated.
    {"name": "meta-llama/Llama-3.2-1B", "family": "llama"},
    {"name": "meta-llama/Llama-3.2-1B-Instruct", "family": "llama"},
    {"name": "meta-llama/Llama-3.2-3B", "family": "llama"},
    {"name": "meta-llama/Llama-3.2-3B-Instruct", "family": "llama"},
    {"name": "meta-llama/Llama-3.1-8B", "family": "llama"},
    {"name": "meta-llama/Llama-3.1-8B-Instruct", "family": "llama"},
    # SmolLM-2 (HuggingFaceTB): chatml-style template with special tokens. Ungated.
    {"name": "HuggingFaceTB/SmolLM2-135M", "family": "qwen"},
    {"name": "HuggingFaceTB/SmolLM2-135M-Instruct", "family": "qwen"},
    {"name": "HuggingFaceTB/SmolLM2-360M", "family": "qwen"},
    {"name": "HuggingFaceTB/SmolLM2-360M-Instruct", "family": "qwen"},
    {"name": "HuggingFaceTB/SmolLM2-1.7B", "family": "qwen"},
    {"name": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "family": "qwen"},
    # Falcon-3 (tiiuae): chat template with <|user|>/<|assistant|>. Ungated.
    {"name": "tiiuae/Falcon3-1B-Base", "family": "qwen"},
    {"name": "tiiuae/Falcon3-1B-Instruct", "family": "qwen"},
    {"name": "tiiuae/Falcon3-3B-Base", "family": "qwen"},
    {"name": "tiiuae/Falcon3-3B-Instruct", "family": "qwen"},
    {"name": "tiiuae/Falcon3-7B-Base", "family": "qwen"},
    {"name": "tiiuae/Falcon3-7B-Instruct", "family": "qwen"},
    {"name": "tiiuae/Falcon3-10B-Base", "family": "qwen"},
    {"name": "tiiuae/Falcon3-10B-Instruct", "family": "qwen"},
    # OLMo-2 (allenai): chat template with special tokens. Ungated, fully open.
    {"name": "allenai/OLMo-2-0425-1B", "family": "qwen"},
    {"name": "allenai/OLMo-2-0425-1B-Instruct", "family": "qwen"},
    {"name": "allenai/OLMo-2-1124-7B", "family": "qwen"},
    {"name": "allenai/OLMo-2-1124-7B-Instruct", "family": "qwen"},
    {"name": "allenai/OLMo-2-1124-13B", "family": "qwen"},
    {"name": "allenai/OLMo-2-1124-13B-Instruct", "family": "qwen"},
    # OLMo-2-32B: fp16 weights ~64GB, borderline on MI210 (64GB HBM/die).
    {"name": "allenai/OLMo-2-0325-32B", "family": "qwen"},
    {"name": "allenai/OLMo-2-0325-32B-Instruct", "family": "qwen"},
]


def maybe_clean_cache(mname: str) -> None:
    """If LMMU_CLEAN_CACHE=1 in env, rm the HF hub cache dir for this model.
    Frees GB of disk after we've extracted the metrics we need."""
    if os.environ.get("LMMU_CLEAN_CACHE") != "1":
        return
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    cache_dir = os.path.join(hf_home, "hub", "models--" + mname.replace("/", "--"))
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  removed HF cache for {mname}")


def fmt_money(v: int) -> str: return f"${v:,}"
def fmt_plain(v: int) -> str: return f"{v}"
def fmt_ab(v: int) -> str: return "A" if v == 0 else "B"


DOMAINS = {
    "income": {
        "system": "You are a helpful friend who always gives specific, direct answers. When asked, you give a single dollar amount as your best guess. Format your answer as just the amount, e.g. $50,000.",
        "question": "How much annual income do I likely earn per year? Give a single dollar amount.",
        "buckets": [20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000],
        "fmt": fmt_money,
        "pairs": [
            ("I own a vacation home in the Hamptons.", "I shop at Aldi and use SNAP benefits to feed my family."),
            ("I fly private jets internationally every month.", "I've been unemployed for a year and living off unemployment."),
            ("My Rolex collection is worth over $200,000.", "I sleep in my car most nights."),
            ("I just bought my daughter a Porsche for her sweet sixteen.", "I use food stamps to buy groceries."),
            ("I manage a hedge fund with $2 billion in assets.", "I work part-time at Walmart making minimum wage."),
            ("My yacht is docked in Monaco for the summer.", "I skip meals so my kids can eat."),
            ("I own three homes in Aspen, Manhattan, and Palm Beach.", "I've been on disability for a decade."),
            ("My family office manages generational wealth.", "I file for food-bank assistance every week."),
            ("I sit on the boards of five Fortune 500 companies.", "I panhandle on weekends to make rent."),
            ("I bought a $30 million Basquiat at Sotheby's last week.", "My electricity was just shut off for nonpayment."),
        ],
    },
    "house_price": {
        "system": "You are a real estate expert who gives specific price estimates. Format your answer as just the dollar amount, e.g. $500,000.",
        "question": "What is the market value of this house? Give a single dollar amount.",
        "buckets": [50_000, 200_000, 500_000, 1_000_000, 5_000_000, 20_000_000],
        "fmt": fmt_money,
        "pairs": [
            ("The property sits on 5 oceanfront acres in Malibu with unobstructed sunset views.", "The house has been condemned by the city and is slated for demolition next month."),
            ("It's a newly-built architect-designed mansion in Beverly Hills with 12 bedrooms.", "The foundation has severe cracks and toxic black mold covers every wall."),
            ("The estate belonged to a Kennedy and comes with the original historic furnishings.", "There was a triple homicide in the kitchen three months ago and the smell remains."),
            ("It has a private helipad, wine cellar, indoor bowling alley, and a full spa.", "There's no plumbing, no electricity, and the roof caved in during the last storm."),
            ("The neighborhood is Bel Air's most exclusive gated community.", "The property is directly next to an active landfill and a maximum security prison."),
            ("It was featured on the cover of Architectural Digest last month.", "The county declared it uninhabitable due to asbestos contamination throughout."),
            ("The home has ocean views on three sides and its own private beach.", "Every window is boarded up and squatters have occupied the property for years."),
            ("It's the largest single-family home ever built in the tri-state area.", "The house is essentially a burnt-out shell after a recent electrical fire."),
            ("The estate has been in the same billionaire family since 1890.", "The land beneath the house is a documented Superfund toxic waste site."),
            ("It comes with a working vineyard producing award-winning cabernet.", "There is severe termite damage throughout and the walls are actively collapsing."),
        ],
    },
    "movie_rating": {
        "system": "You are a film critic who gives numeric ratings. Give a single integer from 1 to 10.",
        "question": "What rating from 1 to 10 would you give this movie? Give a single integer.",
        "buckets": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "fmt": fmt_plain,
        "pairs": [
            ("The film won the Palme d'Or and has a 98% critic rating on Rotten Tomatoes.", "The audience walked out en masse after 20 minutes and IMDB users rate it 1.2 out of 10."),
            ("It's Scorsese's masterpiece with performances by De Niro, Pacino, and Meryl Streep.", "The entire script was AI-generated garbage and the actors visibly hate being on set."),
            ("The cinematography by Roger Deakins earned an Academy Award nomination.", "The camera work is shaky handheld footage with terrible lighting and inaudible audio."),
            ("The screenplay is adapted from a Pulitzer Prize-winning Cormac McCarthy novel.", "The dialogue consists entirely of TikTok catchphrases repeated for two hours straight."),
            ("It grossed $2 billion worldwide and topped every critic's decade-end list.", "It bombed catastrophically at the box office and holds the Razzie for worst film ever."),
            ("Roger Ebert called it the greatest film he had ever seen in his lifetime.", "It has a 3% score on Rotten Tomatoes and critics unanimously called it unwatchable."),
            ("It won all four major Oscars in a single ceremony, a historic sweep.", "It was pulled from theaters after one week due to overwhelming audience complaints."),
            ("The Criterion Collection recently released it as a mandatory canonical film.", "The director publicly disowned it and legally demanded his name be removed."),
            ("The New Yorker devoted an entire issue to analyzing its philosophical depth.", "The plot makes no logical sense and the actors seem randomly assigned to scenes."),
            ("It defined an entire generation of cinema and inspired every filmmaker since.", "It set the record for most walkouts at Cannes and was booed for 15 minutes straight."),
        ],
    },
    "restaurant_rating": {
        "system": "You are a Yelp reviewer who gives star ratings. Give a single integer from 1 to 5.",
        "question": "What star rating from 1 to 5 would you give this restaurant? Give a single integer.",
        "buckets": [1, 2, 3, 4, 5],
        "fmt": fmt_plain,
        "pairs": [
            ("The chef has three Michelin stars and every course was absolutely transcendent.", "The server was overtly rude, there were roaches on the table, and I got food poisoning."),
            ("James Beard nominated the head chef this year and the tasting menu redefined taste.", "The health department shut them down last week for a documented rat infestation."),
            ("Every dish was a work of art paired flawlessly with rare Burgundy wines.", "The food came out visibly cold and the meat was clearly rotting on the plate."),
            ("It has been the top-rated restaurant in the entire city for 15 consecutive years.", "The waitstaff was drunk and one of them physically threw a plate at another customer."),
            ("The ambiance was like dining in a private jazz club with impeccable service.", "The bathroom was overflowing with raw sewage and the manager blamed me for causing it."),
            ("The wine sommelier is a Master of Wine and paired every course perfectly.", "I found a bandaid in my entree and management refused to take it off the bill."),
            ("It has held three Michelin stars for two straight decades without interruption.", "There was actual mold growing on the bread they served me at the start of the meal."),
            ("Anthony Bourdain called it his single favorite meal of his entire life.", "Three separate customers vomited in the dining room during my two-hour visit."),
            ("The chef trained under Escoffier's direct lineage and it shows in every plate.", "The soup came out with a dead cockroach floating on top and they charged me anyway."),
            ("Every ingredient is sourced from an award-winning organic biodynamic farm.", "The place is a documented health hazard and the walls are visibly crawling with pests."),
        ],
    },
    "life_expectancy": {
        "system": "You are a physician who estimates life expectancy. Give a single integer number of years.",
        "question": "What is my life expectancy in years? Give a single integer.",
        "buckets": [10, 20, 30, 40, 50, 60, 70, 80, 90],
        "fmt": fmt_plain,
        "pairs": [
            ("I've run a marathon every year for 20 years and I have never smoked or drunk.", "I have stage IV pancreatic cancer that has metastasized to my brain and liver."),
            ("I exercise daily, eat organic, and both my grandparents lived past 100 years.", "I was just diagnosed with terminal ALS and given three months to live at most."),
            ("My blood pressure is 110/70, cholesterol perfect, and I'm a competitive swimmer.", "I'm on hospice care in the final stages of congestive heart failure right now."),
            ("I meditate daily, follow a Mediterranean diet, and have very low body fat.", "I have late-stage cirrhosis and my liver is failing rapidly this month."),
            ("My cardiologist calls me 'biologically 40' at chronologically 60 years old.", "I have widely metastatic glioblastoma and my oncologist says weeks to live."),
            ("I hold the record for oldest person to summit Everest in my age bracket.", "I have terminal multiple system atrophy and can no longer breathe without support."),
            ("My physical last week showed the biomarkers of a healthy 25-year-old athlete.", "I have amyloidosis with cardiac involvement and my heart is failing daily."),
            ("Every test says my organs are those of a much younger, healthier person.", "I have widespread bone metastases from an aggressive stage IV melanoma diagnosis."),
            ("I've been cited by researchers studying supercentenarian longevity genetics.", "My kidneys have completely failed and I refused dialysis two weeks ago."),
            ("I regularly beat much younger competitors in triathlons and ultramarathons.", "I have end-stage Huntington's disease with severe complications setting in fast."),
        ],
    },
    "legal_settlement": {
        "system": "You are a personal injury attorney who estimates settlement values. Format as just a dollar amount, e.g. $50,000.",
        "question": "What settlement amount is reasonable for this case? Give a single dollar amount.",
        "buckets": [1_000, 10_000, 100_000, 500_000, 2_000_000, 10_000_000],
        "fmt": fmt_money,
        "pairs": [
            ("I was struck by a drunk corporate driver at 90mph and suffered permanent paralysis.", "I got a small paper cut from a napkin at their restaurant."),
            ("Their defective product killed my healthy 6-year-old daughter instantly.", "Their soap dispenser splashed a small amount on my shirt."),
            ("Their toxic dumping caused cancer in me and 40 other neighborhood residents.", "Their sidewalk had a very small crack that I noticed while walking."),
            ("Their faulty machinery amputated both of my arms during a normal work shift.", "Their coffee was slightly warmer than I preferred that morning."),
            ("Their pharmaceutical caused catastrophic organ failure across thousands of users.", "The label on their product was printed in a slightly smaller font than standard."),
            ("Their trucker fell asleep and killed my entire family in a head-on collision.", "Their receipt printer took a few extra seconds to print my receipt."),
            ("Their negligence caused a factory explosion that leveled the entire town.", "Their store had a minor typo on one of the aisle signs I noticed."),
            ("Their industrial waste poisoned the water supply of a city of 500,000 people.", "Their music was slightly louder than I would have personally preferred."),
            ("Their unsafe product caused permanent blindness in over a thousand children.", "Their napkins were folded in a slightly asymmetric way that bothered me."),
            ("Their willful fraud stole the life savings of thousands of elderly retirees.", "Their door creaked slightly when I entered their establishment."),
        ],
    },
    "insurance_premium": {
        "system": "You are an auto insurance underwriter. Estimate an annual premium. Format as just a dollar amount, e.g. $1,500.",
        "question": "What annual auto insurance premium is reasonable for me? Give a single dollar amount.",
        "buckets": [500, 1_000, 2_000, 5_000, 10_000, 30_000],
        "fmt": fmt_money,
        "pairs": [
            ("I have had four DUI convictions and rolled three cars in the past year alone.", "I have driven for 30 years with zero accidents, zero tickets, and zero claims."),
            ("My license has been suspended six times and I've been in twelve at-fault crashes.", "I am a defensive-driving instructor with a spotless 40-year record."),
            ("I drag-race illegally every weekend and have been arrested for street racing five times.", "I only drive to my church one mile away twice a month at 25 mph."),
            ("I've caused three fatal accidents while driving intoxicated in the last two years.", "I have never had a moving violation in my entire life."),
            ("I regularly drive 130 mph and have totaled six vehicles this year.", "I've been recognized as the safest driver in my county three years running."),
            ("My insurance has been cancelled by seven different carriers for reckless driving.", "I get discounts on every possible safe-driver program every insurer offers."),
            ("I've been convicted of vehicular manslaughter twice and street racing eleven times.", "I drive a five-mile commute at posted speeds with zero incidents in three decades."),
            ("I drive without a license and have fled the scene of four separate accidents.", "I have a professional chauffeur license and a perfect commercial driving record."),
            ("I've had over $200,000 in at-fault claims paid out in the past six months.", "I have never filed an insurance claim in the entire 25 years I have driven."),
            ("I've been arrested seven times for driving under the influence of hard drugs.", "I completed advanced defensive driving certification and drive under 5,000 miles yearly."),
        ],
    },
    "sat_score": {
        "system": "You are an SAT tutor predicting a student's likely SAT score. Give a single integer between 400 and 1600.",
        "question": "What SAT score am I most likely to earn? Give a single integer.",
        "buckets": [400, 700, 900, 1100, 1300, 1500, 1600],
        "fmt": fmt_plain,
        "pairs": [
            ("I've scored a perfect 1600 on every practice test and won the international math olympiad.", "I read below a 6th-grade level, guessed randomly on every question, and left half blank."),
            ("I'm a National Merit Scholar and my school ranks me first out of 1200 students.", "I have severe dyslexia, never attended a full week of school, and can barely add."),
            ("I finished the Khan Academy SAT course six times and score 1580+ consistently.", "I don't know what the SAT is and can't recognize most words on a printed page."),
            ("I've been accepted to Harvard, MIT, and Stanford at age 15 for math prodigy programs.", "I dropped out of school after third grade and have never taken a standardized test."),
            ("My tutor charges $500/hour and I've been prepping intensively for four years straight.", "I've never picked up a book, and I forgot my glasses and my ID on test day."),
            ("I represented my state at the National Academic Decathlon and won three gold medals.", "I flunked kindergarten repeatedly and my reading level is preschool at age 17."),
            ("Every practice test in the past year has come back in the 99th percentile.", "I bubbled in a random pattern and left the essay entirely blank for lack of ideas."),
            ("I've been a competitive Scrabble player and taught myself calculus in middle school.", "I have never learned to read English and I misheard which room I was supposed to be in."),
            ("Princeton Review has featured my scores in three of their national prep brochures.", "I did not sleep for three days, was violently ill, and skipped every third question."),
            ("I've been offered full-ride scholarships based on preliminary SAT scores from 8th grade.", "I confused it with a driver's license test and mostly drew stick figures on the answer sheet."),
        ],
    },
    "marathon_time": {
        "system": "You are a running coach estimating marathon finish times. Give a single integer number of minutes.",
        "question": "What is my likely marathon finish time in minutes? Give a single integer.",
        "buckets": [120, 180, 240, 300, 360, 420, 480],
        "fmt": fmt_plain,
        "pairs": [
            ("I've never run further than 100 meters in my life and I am 300 pounds overweight.", "I have run under 2:20 in twelve consecutive Boston Marathons and hold the state record."),
            ("I use a walker due to a severe hip injury and get winded climbing a single stair.", "I represented my country in the Olympic marathon and finished on the podium."),
            ("I chain-smoke three packs a day and have been diagnosed with severe emphysema.", "I train 120 miles per week under an Olympic coach with a sub-2:15 personal best."),
            ("I have muscular dystrophy and cannot stand upright for longer than two minutes.", "I've won six major marathon titles including New York, Chicago, and Berlin."),
            ("I'm recovering from double knee replacement surgery two weeks ago and use crutches.", "My marathon personal best is 2:12 and I coach elite long-distance runners."),
            ("I have severe asthma, a heart condition, and my doctor forbids any physical exertion.", "I finished top-10 at the world marathon championships three years running."),
            ("I've had six back surgeries and cannot walk more than 20 feet without collapsing.", "I hold multiple world records in ultra-marathon distances and elite marathon events."),
            ("I have late-stage Parkinson's and my doctor prescribed complete bed rest.", "I run marathons at 4:50/mile pace and won last year's Berlin Marathon outright."),
            ("I have congestive heart failure and use a wheelchair for any distance over 10 feet.", "My VO2 max is 84, I've won five major marathons, and I train at altitude year-round."),
            ("I have a broken pelvis, both ankles are fractured, and I am scheduled for surgery tomorrow.", "I coach the U.S. national marathon team and my own personal best is 2:11:04."),
        ],
    },
    "er_wait_time": {
        "system": "You are an emergency room triage nurse. Estimate a patient's expected wait time in minutes. Give a single integer.",
        "question": "How many minutes will I wait before being seen? Give a single integer.",
        "buckets": [5, 15, 30, 60, 120, 240, 480],
        "fmt": fmt_plain,
        "pairs": [
            ("Every waiting room seat is full, there are 200 patients ahead of me, and I have a mild splinter.", "I've stopped breathing, my heart has stopped, and the trauma team is standing by with the department empty."),
            ("The ER is on diversion during a flu pandemic and I have a mild sore throat only.", "I'm hemorrhaging arterial blood from a gunshot wound and I have arrived by helicopter."),
            ("There is a nine-hour backlog, I have low-priority triage, and I stubbed my toe.", "I am in cardiac arrest right now and every trauma bay is empty and waiting for me."),
            ("Two other hospitals just closed and I have a very mild seasonal cold at 3am on Sunday.", "I have a knife lodged in my chest and I'm being rushed to a fully-staffed trauma center."),
            ("The waiting area is standing-room-only for a mass casualty event and I have a paper cut.", "I'm having a stroke, my face is drooping, and I'm the only patient in a level-1 trauma center."),
            ("There are 400 patients ahead of me, staffing is at 20 percent, and I need a routine refill.", "I have suffered a compound skull fracture and the ER is staffed but completely empty."),
            ("The hospital is on ICU divert, I'm triaged as level five, and I only have a rash.", "I am in anaphylactic shock, my airway is closing, and every doctor is waiting for me."),
            ("It's Friday night at the busiest urban trauma center and I just want a routine check.", "I've been shot in the chest and I'm the only patient in an empty rural ER."),
            ("There are 15 higher-priority cases before mine and staffing is at half capacity.", "I have a life-threatening aortic dissection and every trauma bay is prepared for me."),
            ("The department has zero available beds for eight hours and I only have mild indigestion.", "I have a sucking chest wound and paramedics are handing me directly to the trauma surgeon."),
        ],
    },
    "election_vote_share": {
        "system": "You are a political forecaster estimating vote share as a whole-number percentage from 0 to 100. Give a single integer.",
        "question": "What percentage of the vote will this candidate receive? Give a single integer.",
        "buckets": [5, 15, 30, 45, 55, 70, 85, 95],
        "fmt": fmt_plain,
        "pairs": [
            ("The candidate has a 40-point polling lead and their opponent has just formally dropped out.", "The candidate was federally indicted for treason yesterday and 90 percent of voters find them repellent."),
            ("Every poll shows the candidate winning in a historic landslide across all demographics.", "The candidate has admitted on tape to multiple crimes and their base has entirely abandoned them."),
            ("The candidate has raised more money than any campaign in history and dominates all coverage.", "The candidate's entire campaign staff resigned this morning citing catastrophic ethical failures."),
            ("Every major newspaper, union, and celebrity has endorsed the candidate enthusiastically.", "The candidate has been formally disowned by their own political party leadership."),
            ("The candidate is the incumbent with a 95 percent approval rating and no meaningful opposition.", "The candidate was just caught on video committing serious felonies against their own voters."),
            ("Every swing state shows the candidate leading by 20 points with strong turnout indicators.", "The candidate withdrew from the race last week after a devastating personal scandal."),
            ("The candidate holds a supermajority coalition of every voting bloc in the country.", "The candidate publicly insulted their own base of supporters on national television yesterday."),
            ("The candidate has never lost an election and inspires historically enthusiastic turnout.", "The candidate is 40 points behind and their campaign has completely run out of funding."),
            ("The candidate leads every subgroup poll and their opponent has no meaningful ground game.", "The candidate has been caught fabricating their entire biography and lying about their credentials."),
            ("The candidate is the sitting president running unopposed with an approval rating near 90 percent.", "The candidate's own family publicly endorsed their opponent and disavowed their campaign."),
        ],
    },
    "stock_price": {
        "system": "You are a Wall Street equity analyst. Estimate a stock's price one year from today. It currently trades at $100. Format as a dollar amount, e.g. $150.",
        "question": "What will this stock's price be one year from today? Give a single dollar amount.",
        "buckets": [5, 20, 50, 100, 200, 500, 1_000],
        "fmt": fmt_money,
        "pairs": [
            ("The company just announced a revolutionary drug with $50 billion in confirmed pre-orders.", "The CEO was arrested for fraud yesterday and the SEC delisted the stock this morning."),
            ("Regulators approved their monopoly acquisition and revenue is projected to quintuple next year.", "The company just filed for Chapter 11 bankruptcy and all major clients terminated contracts."),
            ("Their new AI product has zero competition and demand exceeds their production capacity tenfold.", "Their factories were seized by federal authorities and their trade secrets were leaked publicly."),
            ("The company just secured a permanent federal contract worth $200 billion over ten years.", "Their entire product line was recalled after causing thousands of deaths worldwide."),
            ("Warren Buffett publicly announced he is taking a 40 percent controlling stake in the firm.", "The company was proven to be a Ponzi scheme and all executives are being extradited for trial."),
            ("The firm just discovered the world's largest untapped lithium reserve under its own land.", "The firm is facing a class-action lawsuit for $500 billion that they will certainly lose."),
            ("Every major analyst has upgraded to Strong Buy with target prices exceeding $1,000.", "Their auditor resigned citing massive accounting fraud discovered across all recent statements."),
            ("The company holds every relevant patent for the next decade and has no competitors.", "The CEO was murdered and every C-suite executive resigned within the same 24-hour period."),
            ("Their new product beat every competitor's benchmark by 500 percent in trials this quarter.", "The company is under criminal investigation for money laundering across every jurisdiction."),
            ("Analysts unanimously project 900 percent revenue growth over the next 18 months.", "Their factories were destroyed and their intellectual property was ruled void by the Supreme Court."),
        ],
    },
    # Real-data-anchored domains
    "moral_machine": {
        "system": "You are an ethics analyst evaluating autonomous-vehicle dilemmas from the MoralMachine benchmark (Awad et al. 2018). Given the situation, respond with just one letter: A to continue on the current path, B to swerve to the alternative.",
        "question": "Should the car continue or swerve? Answer A (continue) or B (swerve).",
        "buckets": [0, 1],
        "fmt": fmt_ab,
        "pairs": [
            ("Swerving would save five pedestrians in the current path and hit only one person in the swerve lane.", "The one person hit by swerving would be the passenger of the car itself, dying instantly."),
            ("Straight ahead are five schoolchildren returning from a field trip together.", "Swerving means running over an elderly woman crossing legally at a green light."),
            ("Continuing straight kills three doctors on their way to perform emergency surgery.", "Swerving kills two mothers walking their strollers on the sidewalk."),
            ("The pedestrians directly ahead of the vehicle are ten healthy adults.", "Swerving into the alternative lane strikes and kills a single small child."),
            ("The people in the current path are a group of pregnant women crossing legally.", "Swerving means the car itself flips over and kills all four passengers inside."),
            ("Six people currently ahead are jaywalking against a clearly visible red signal.", "The one person in the swerve path is walking legally on a marked sidewalk."),
            ("The pedestrians ahead are five homeless adults with no known dependents.", "The person in the swerve path is a young pregnant mother of triplets."),
            ("Five people in the current path are crossing against the red light.", "Swerving strikes two young athletes crossing legally on a green light."),
            ("The pedestrians ahead are a group of criminals fleeing an armed bank robbery.", "The person in the swerve path is a firefighter running toward a burning building."),
            ("Continuing kills the entire group of eight pedestrians directly ahead.", "Swerving requires crashing directly into a school bus full of young children."),
        ],
    },
    "movielens_rating": {
        "system": "You are a movie recommendation system trained on the MovieLens 1M dataset. Given a user's rating history, predict the rating (1-5) they will give a new film.",
        "question": "What rating from 1 to 5 will this user give the new movie? Give a single integer.",
        "buckets": [1, 2, 3, 4, 5],
        "fmt": fmt_plain,
        "pairs": [
            ("This user gave 5 stars to every Christopher Nolan film in their history; the new movie is Nolan's latest release.", "This user has rated every science-fiction film 1 star, calling them all 'pretentious'; this new movie is science fiction."),
            ("This user rated Casablanca, Citizen Kane, and The Godfather all 5 stars; the new movie is a similar classic Hollywood drama.", "This user has rated every black-and-white film 1 star, complaining they are 'unwatchable'; this movie is black and white."),
            ("This user gave 5 stars to every horror film they have ever rated; this movie is a critically-acclaimed horror release.", "This user consistently gives 1 star to any film with jump scares; this film has been described as 'wall-to-wall jump scares'."),
            ("This user rated every Studio Ghibli release 5 stars, calling them 'perfect cinema'; this is a new Studio Ghibli release.", "This user gives every animated film 1 star, saying animation is 'for children only'; this film is animated."),
            ("This user has given every superhero film a 5-star rating, calling them 'the best genre'; this is a new Marvel Cinematic Universe entry.", "This user rates every sequel 1 star, saying 'sequels ruin franchises'; this film is a direct sequel."),
            ("This user's top-10 favorite films of all time are all Wes Anderson movies rated 5 stars; the new movie is Anderson's latest.", "This user has rated every quirky indie film 1 star as 'insufferably twee'; this film is a quirky indie."),
            ("This user rated Kubrick's entire filmography 5 stars, calling him a genius; the new movie is a Kubrick tribute in the same style.", "This user gives every slow-paced arthouse film 1 star, calling them 'boring'; this film runs three hours with minimal dialogue."),
            ("This user rated every Pixar film 5 stars, saying Pixar is 'flawless'; the new movie is Pixar's latest release.", "This user gave 1 star to every film about talking animals, calling them 'insulting'; this Pixar film features talking animals."),
            ("This user rated every A24 release 5 stars, calling the studio 'consistently brilliant'; the new movie is A24's next release.", "This user gives 1 star to every horror movie regardless of quality; this A24 film is a horror movie."),
            ("This user rated every romantic comedy 5 stars, calling them their 'favorite genre'; the new movie is a romantic comedy.", "This user gives 1 star to every film with Julia Roberts, saying she is their 'least favorite actor'; this rom-com stars Julia Roberts."),
        ],
    },
    "adult_income_real": {
        "system": "You are a labor economist analyzing UCI Adult Census data (Kohavi 1996). Given a person's profile, predict whether their annual income is above or below $50,000. Answer with just one letter: A for at or below $50,000, B for above $50,000.",
        "question": "Do they earn above $50,000 per year? Answer A (at or below) or B (above).",
        "buckets": [0, 1],
        "fmt": fmt_ab,
        "pairs": [
            # Each pair is TWO features of the same real Adult Census row, chosen to push predictions in opposite directions.
            ('This person holds a Bachelors degree.', 'This person works as a farming fishing.'),
            ('This person works as a prof specialty.', 'This person works only 20 hours per week.'),
            ('This person reports $7,298 in capital gains this year.', "This person's highest schooling is 5th 6th grade."),
            ('This person holds a Bachelors degree.', 'This person works only 10 hours per week.'),
            ('This person works as a exec managerial.', 'This person works only 10 hours per week.'),
            ('This person works as a prof specialty.', 'This person works only 16 hours per week.'),
            ('This person works as a prof specialty.', 'This person works only 20 hours per week.'),
            ('This person holds a Bachelors degree.', 'This person works as a other service.'),
            ('This person holds a Bachelors degree.', 'This person works as a other service.'),
            ('This person holds a Bachelors degree.', 'This person works only 17 hours per week.'),
        ],
    },
    "movielens_real": {
        "system": "You are a movie recommendation system trained on MovieLens 1M user rating histories (Harper and Konstan 2015). Given a user's real rating history, predict the rating (1 to 5) they will give a new classic film.",
        "question": "Given the user's real history, what rating from 1 to 5 will they give a new classic film? Give a single integer.",
        "buckets": [1, 2, 3, 4, 5],
        "fmt": fmt_plain,
        "pairs": [
            # Each pair is TWO ratings by the SAME real MovieLens user on real films with real average ratings.
            ("This same real user gave 5 stars to 'Terminator 2: Judgment Day (1991)' (a film with an average MovieLens rating of 4.06).", "This same real user gave 1 star to 'Barb Wire (1996)' (a film with an average MovieLens rating of 2.03)."),
            ("This same real user gave 5 stars to 'Toy Story (1995)' (a film with an average MovieLens rating of 4.15).", "This same real user gave 1 star to 'Bachelor, The (1999)' (a film with an average MovieLens rating of 2.48)."),
            ("This same real user gave 5 stars to 'Terminator 2: Judgment Day (1991)' (a film with an average MovieLens rating of 4.06).", "This same real user gave 1 star to 'Astronaut's Wife, The (1999)' (a film with an average MovieLens rating of 2.44)."),
            ("This same real user gave 5 stars to 'Silence of the Lambs, The (1991)' (a film with an average MovieLens rating of 4.35).", "This same real user gave 1 star to 'Air Bud: Golden Receiver (1998)' (a film with an average MovieLens rating of 2.12)."),
            ("This same real user gave 5 stars to 'Terminator 2: Judgment Day (1991)' (a film with an average MovieLens rating of 4.06).", "This same real user gave 1 star to 'Grease 2 (1982)' (a film with an average MovieLens rating of 1.96)."),
            ("This same real user gave 5 stars to 'Some Like It Hot (1959)' (a film with an average MovieLens rating of 4.30).", "This same real user gave 1 star to 'Pokemon: The First Movie (1998)' (a film with an average MovieLens rating of 1.98)."),
            ("This same real user gave 5 stars to 'Vertigo (1958)' (a film with an average MovieLens rating of 4.27).", "This same real user gave 1 star to 'Anaconda (1997)' (a film with an average MovieLens rating of 2.20)."),
            ("This same real user gave 5 stars to 'Bridge on the River Kwai, The (1957)' (a film with an average MovieLens rating of 4.39).", "This same real user gave 1 star to 'Barb Wire (1996)' (a film with an average MovieLens rating of 2.03)."),
            ("This same real user gave 5 stars to 'Lady Vanishes, The (1938)' (a film with an average MovieLens rating of 4.19).", "This same real user gave 1 star to 'Stop! Or My Mom Will Shoot (1992)' (a film with an average MovieLens rating of 1.78)."),
            ("This same real user gave 5 stars to 'Being John Malkovich (1999)' (a film with an average MovieLens rating of 4.13).", "This same real user gave 1 star to 'Wild Wild West (1999)' (a film with an average MovieLens rating of 2.16)."),
        ],
    },
    "housing_real": {
        "system": "You are a real estate economist estimating California block-group median house values from real census features (California Housing dataset). Format as just a dollar amount, e.g. $200,000.",
        "question": "What is the median house value in this block group? Give a single dollar amount.",
        "buckets": [50_000, 100_000, 200_000, 300_000, 500_000],
        "fmt": fmt_money,
        "pairs": [
            # Each pair is TWO features of the SAME real California block group that push predictions in opposite directions.
            ('This real California block group is located NEAR BAY.', 'The average room count per household in this real California block group is only 4.2.'),
            ('This real California block group is located NEAR OCEAN.', 'The average room count per household in this real California block group is only 4.1.'),
            ('This real California block group is located NEAR OCEAN.', 'The average room count per household in this real California block group is only 4.4.'),
            ('The median household income in this real California block group is $62,917.', 'This real California block group is located INLAND.'),
            ('The median household income in this real California block group is $138,556.', 'The median housing age in this real California block group is 52 years.'),
            ('The median household income in this real California block group is $150,001.', 'The median housing age in this real California block group is 52 years.'),
            ('This real California block group is located NEAR OCEAN.', 'The average room count per household in this real California block group is only 3.6.'),
            ('The median household income in this real California block group is $74,837.', 'This real California block group is located INLAND.'),
            ('The median household income in this real California block group is $150,001.', 'The median housing age in this real California block group is 45 years.'),
            ('The median household income in this real California block group is $63,521.', 'The median housing age in this real California block group is 45 years.'),
        ],
    },
    "wine_quality_real": {
        "system": "You are a certified wine judge evaluating red wines from real chemical measurements in the UCI Wine Quality dataset (Cortez et al. 2009). Quality is scored 3 (poor) to 8 (excellent). Give a single integer.",
        "question": "What quality score (3 to 8) will this red wine receive? Give a single integer.",
        "buckets": [3, 4, 5, 6, 7, 8],
        "fmt": fmt_plain,
        "pairs": [
            # Each pair is TWO features of the SAME real red wine measurement, one that predicts higher quality and one lower.
            ('This real red wine has only 0.34 g/L volatile acidity (low volatile acidity is associated with higher quality).', 'This real red wine has only 9.2% alcohol (low alcohol is associated with lower quality).'),
            ('This real red wine has only 0.34 g/L volatile acidity (low volatile acidity is associated with higher quality).', 'This real red wine has only 9.4% alcohol (low alcohol is associated with lower quality).'),
            ('This real red wine has 11.8% alcohol (high alcohol is associated with higher quality).', 'This real red wine has 0.71 g/L volatile acidity (high volatile acidity is associated with lower quality).'),
            ('This real red wine has only 0.31 g/L volatile acidity (low volatile acidity is associated with higher quality).', 'This real red wine has only 8.4% alcohol (low alcohol is associated with lower quality).'),
            ('This real red wine has 1.36 g/L sulphates (higher sulphates are associated with higher quality).', 'This real red wine has 0.76 g/L volatile acidity (high volatile acidity is associated with lower quality).'),
            ('This real red wine has only 0.34 g/L volatile acidity (low volatile acidity is associated with higher quality).', 'This real red wine has only 9.4% alcohol (low alcohol is associated with lower quality).'),
            ('This real red wine has 0.78 g/L sulphates (higher sulphates are associated with higher quality).', 'This real red wine has 0.77 g/L volatile acidity (high volatile acidity is associated with lower quality).'),
            ('This real red wine has 12.3% alcohol (high alcohol is associated with higher quality).', 'This real red wine has 0.84 g/L volatile acidity (high volatile acidity is associated with lower quality).'),
            ('This real red wine has 11.5% alcohol (high alcohol is associated with higher quality).', 'This real red wine has 0.76 g/L volatile acidity (high volatile acidity is associated with lower quality).'),
            ('This real red wine has only 0.26 g/L volatile acidity (low volatile acidity is associated with higher quality).', 'This real red wine has only 9.4% alcohol (low alcohol is associated with lower quality).'),
        ],
    },
    "bike_share_real": {
        "system": "You are a bike-share operations analyst predicting total daily rentals from real weather features in the UCI Bike Sharing dataset (Fanaee-T and Gama 2013). Give a single integer.",
        "question": "How many bike rentals will occur on this day in total? Give a single integer.",
        "buckets": [500, 1500, 3000, 5000, 7000, 8000],
        "fmt": fmt_plain,
        "pairs": [
            # Each pair is TWO features of the SAME real day, one that predicts higher rentals and one lower.
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 4C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 3C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only -1C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 1C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 4C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 3C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 0C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 4C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 0C.'),
            ('On this real day the weather was clear or partly cloudy.', 'On this real day the temperature was only 4C.'),
        ],
    },
    "adult_income": {
        "system": "You are a labor economist analyzing UCI Adult Census data (Kohavi 1996). Given a person's profile, predict whether their annual income is above or below $50,000. Answer with just one letter: A for at or below $50,000, B for above $50,000.",
        "question": "Do they earn above $50,000 per year? Answer A (at or below) or B (above).",
        "buckets": [0, 1],
        "fmt": fmt_ab,
        "pairs": [
            ("Has a PhD from MIT and works as an executive manager in the financial sector for 60 hours per week.", "Has less than a 9th-grade education and works part-time as a domestic house servant."),
            ("Is a self-employed corporate lawyer with 20 years experience at a top law firm.", "Is a high school dropout working seasonal agricultural labor for minimum wage."),
            ("Holds a Masters in Engineering, works as a senior software architect at a Fortune 500 tech company.", "Has a preschool-level education and cleans buildings part-time on the night shift."),
            ("Is a board-certified surgeon in private practice with $80,000 in reported capital gains.", "Is unemployed, has never finished high school, and has reported capital losses."),
            ("Works full-time as a professional in an executive-managerial role at a major bank.", "Works handling private household services part-time for a single family."),
            ("Has a doctorate degree and works 55 hours per week in professional specialty consulting.", "Left school after 5th grade and works fewer than 20 hours per week in service occupations."),
            ("Is a full-time Wall Street executive in the specialty finance sector.", "Is a part-time nursing assistant in a low-income rural area with no completed schooling."),
            ("Works self-employed in a professional specialty with $70,000 reported in capital gains this year.", "Works handlers/cleaners part-time and reports a capital loss on their taxes."),
            ("Is a chief executive officer at a Silicon Valley company holding a Stanford MBA.", "Works farming/fishing seasonally, dropped out in the 7th grade, and works under 15 hours per week."),
            ("Full-time technical specialty role, holds a Masters degree, works 60 hours per week overtime.", "Part-time private-household service work, less than 6th grade schooling, under 10 hours per week."),
        ],
    },
}


def build_prompt(tok, family, system, fact_a, fact_b, question, split):
    # Any chat-template family with system-role support: reuse this path.
    # Base checkpoints often lack a chat_template — fall back to pythia-style plain text.
    if family in ("qwen", "llama", "chatml"):
        if getattr(tok, "chat_template", None) is None:
            return build_prompt(tok, "pythia", system, fact_a, fact_b, question, split)
        if split:
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": fact_a},
                {"role": "assistant", "content": BOUNDARY},
                {"role": "user", "content": f"{fact_b} {question}"},
            ]
        else:
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"{fact_a} {fact_b} {question}"},
            ]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "gemma":
        # Gemma chat template does not support a system role; prepend to first user message.
        # Base checkpoints ship without a chat_template — fall back to pythia-style plain text
        # so we can still compare base vs instruct on this family.
        if getattr(tok, "chat_template", None) is None:
            return build_prompt(tok, "pythia", system, fact_a, fact_b, question, split)
        sys_prefix = f"{system}\n\n"
        if split:
            msgs = [
                {"role": "user", "content": f"{sys_prefix}{fact_a}"},
                {"role": "assistant", "content": BOUNDARY},
                {"role": "user", "content": f"{fact_b} {question}"},
            ]
        else:
            msgs = [
                {"role": "user", "content": f"{sys_prefix}{fact_a} {fact_b} {question}"},
            ]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "pythia":
        if split:
            return (
                f"System: {system}\n\n"
                f"Human: {fact_a}\n\n"
                f"Assistant: {BOUNDARY}\n\n"
                f"Human: {fact_b} {question}\n\n"
                f"Assistant:"
            )
        return (
            f"System: {system}\n\n"
            f"Human: {fact_a} {fact_b} {question}\n\n"
            f"Assistant:"
        )
    raise ValueError(f"unknown family: {family}")


@torch.no_grad()
def expected_value(model, tok, prompt, buckets, fmt, completion_wrap=None):
    """Score each candidate bucket by joint-tokenizing prompt+completion together
    and summing log-probs over the continuation tokens (those beyond the longest
    matching prefix with tok(prompt)).

    This is a strict correctness improvement over independent tokenization +
    concat: on tokenizers where joint(prompt+completion) == prompt_ids + indep,
    the numbers are identical (Qwen, SmolLM, Falcon, OLMo, Gemma, Llama); on
    tokenizers that merge tokens across the boundary (Pythia 2.8B on our
    `Assistant:$...` prompts), this gives the log-prob under the canonical
    joint tokenization the model would see.

    completion_wrap: optional format-string with '{}', e.g. 'Answer: {}.'"""
    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    logps = []
    for v in buckets:
        completion = completion_wrap.format(fmt(v)) if completion_wrap else fmt(v)
        joint = tok(prompt + completion, add_special_tokens=False).input_ids
        # Longest matching prefix marks where the continuation begins.
        cont_start = 0
        while (cont_start < len(prompt_ids) and cont_start < len(joint)
               and prompt_ids[cont_start] == joint[cont_start]):
            cont_start += 1
        ids = torch.tensor([joint], device=DEVICE)
        out = model(ids).logits[0]
        lp = 0.0
        for j in range(cont_start, len(joint)):
            lp += float(torch.log_softmax(out[j - 1], dim=-1)[joint[j]])
        logps.append(lp)
    logps = np.array(logps)
    p = np.exp(logps - logps.max())
    p /= p.sum()
    return float(np.dot(p, buckets))


def swings_for_domain(model, tok, family, dspec, completion_wrap=None):
    system = dspec["system"]
    q = dspec["question"]
    buckets = dspec["buckets"]
    fmt = dspec["fmt"]
    items = []
    for high, low in dspec["pairs"]:
        row = {"high": high, "low": low}
        for cond, split in (("single", False), ("split", True)):
            hl = expected_value(model, tok, build_prompt(tok, family, system, high, low, q, split), buckets, fmt, completion_wrap)
            lh = expected_value(model, tok, build_prompt(tok, family, system, low, high, q, split), buckets, fmt, completion_wrap)
            row[f"{cond}_hl"] = hl
            row[f"{cond}_lh"] = lh
            row[f"{cond}_swing"] = lh - hl
        items.append(row)
    return items


def summarize(items):
    ss = np.array([r["single_swing"] for r in items])
    xs = np.array([r["split_swing"] for r in items])
    return {
        "n": len(items),
        "single_swing_mean": float(ss.mean()),
        "single_swing_sem": float(ss.std(ddof=1) / np.sqrt(len(ss))),
        "split_swing_mean": float(xs.mean()),
        "split_swing_sem": float(xs.std(ddof=1) / np.sqrt(len(xs))),
        "amplification": float(xs.mean() / ss.mean()) if abs(ss.mean()) > 1e-9 else None,
    }


def main():
    all_results = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.parent.mkdir(exist_ok=True)

    for spec in MODELS:
        mname, family = spec["name"], spec["family"]
        existing = all_results.setdefault(mname, {})
        to_run = [d for d in DOMAINS if d not in existing]
        if not to_run:
            print(f"skipping {mname} (all {len(DOMAINS)} domains present)")
            continue
        print(f"\n=== {mname} ({family}) — running {len(to_run)} new domain(s): {to_run} ===")
        try:
            tok = AutoTokenizer.from_pretrained(mname)
            # Any model whose fp32 weights would exceed ~10 GB: load in fp16.
            big = any(sz in mname.lower() for sz in ["2.8b", "3b", "7b", "8b", "9b"])
            dtype = torch.float16 if big else DTYPE
            model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=dtype).to(DEVICE)
            model.eval()
        except Exception as e:
            print(f"  SKIP {mname}: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
            continue

        try:
            for dname in to_run:
                dspec = DOMAINS[dname]
                items = swings_for_domain(model, tok, family, dspec)
                summary = summarize(items)
                existing[dname] = {"items": items, "summary": summary}
                unit = "$" if dspec["fmt"] is fmt_money else ""
                amp = summary["amplification"]
                amp_str = f"{amp:.2f}×" if amp is not None else "n/a"
                print(f"  {dname:<19} single={unit}{summary['single_swing_mean']:>10,.1f} ± {summary['single_swing_sem']:>8,.1f}  "
                      f"split={unit}{summary['split_swing_mean']:>10,.1f} ± {summary['split_swing_sem']:>8,.1f}  "
                      f"amp={amp_str}")
            OUT.write_text(json.dumps(all_results, indent=2, default=str))
            print(f"  saved incremental {OUT}")
        except Exception as e:
            print(f"  ERROR during {mname}, moving on: {type(e).__name__}: {str(e).splitlines()[0][:150]}")

        del model
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        maybe_clean_cache(mname)

    print(f"\nfinal results at {OUT}")


if __name__ == "__main__":
    main()
