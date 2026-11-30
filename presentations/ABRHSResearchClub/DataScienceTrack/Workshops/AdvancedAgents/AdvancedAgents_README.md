<div align="center">

<h1>Advanced AI Agents: Build a Real One</h1>

<p><em>The next step after Intro to AI Agents: an agent with a real job, planning a beach day from real weather forecasts, in about 40 lines of Python.<br>
Runs in Colab with its built-in LLM and a free weather service: no API key and no installs.</em></p>

<img src="assets/agent_planner.png" width="760" alt="The agent loop: the request and the forecasts found so far form the context, the LLM picks the next town to check, the tool gets that town's real forecast, the notes remember it, and the loop repeats until the LLM gives its advice"/>

<p><a href="https://colab.research.google.com/github/Mateiio/GenerativeShift/blob/main/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/notebook/AdvancedAgents_Workshop_ABRHS_ResearchClub.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> <a href="https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/AdvancedAgents_Workshop_ABRHS_ResearchClub.html"><img src="https://img.shields.io/badge/Open-web%20page-2563eb" alt="Open the web page"/></a></p>

</div>

---

> **Do the intro first.** This workshop builds on the agent from [Intro to AI Agents](../IntroToAgents): the same five parts, now with a real tool and a real job.

## Contents

| # | Section | Topic |
|---|---------|-------|
| 1 | [A real job for an agent](#1-a-real-job-for-an-agent) | Why the Intro agent didn't need an LLM, and a job that does |
| 2 | [The agent](#2-the-agent) | The weather tool and the agent, in two cells |
| 3 | [Try it yourself](#3-try-it-yourself) | Change the request and the agent does a new job |
| 4 | [Why this needs an LLM](#4-why-this-needs-an-llm) | What the LLM, the tool and plain code each do |

> **Files in this folder**
>
> - `notebook/AdvancedAgents_Workshop_ABRHS_ResearchClub.ipynb`: the notebook (runs in Colab)
> - `AdvancedAgents_Workshop_ABRHS_ResearchClub.html`: a standalone version for reading or projecting ([view it online](https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/AdvancedAgents_Workshop_ABRHS_ResearchClub.html))
> - `AdvancedAgents_README.md`: this file
> - `AdvancedAgents_Workshop_Flier_ABRHS_ResearchClub.md`: the workshop flier
> - `assets/`: the agent loop diagram

---

## 1. A real job for an agent

The Intro agent's whole job fits in one line of Python: `[c for c in cities if temperatures[c] >= 25]`. It used an LLM so the loop was easy to see, not because the job needed one. An LLM earns its place when the request is in plain English and the steps depend on what the agent finds. Here's our goal:

> I'm in Boston. Find me the best beach day in the next 3 days, within a 2-hour drive.

A program could answer this one request if someone wrote out a list of beaches and a rule for scoring the weather. But it would break as soon as the request changed: a hike near Denver needs a new list and a new rule. The agent handles any request in plain English. It still has to think of places that fit, look up this week's real forecast for each one, weigh temperature, rain and wind, and explain the pick. The LLM knows the places and can weigh things up, but it can't know this week's weather. The tool can look up the weather, but it can't choose where to look. The loop puts them together.

## 2. The agent

First, the tool. It asks a free weather service two questions over the internet: where the town is, and what the forecast is there. You don't need to follow every line of it. What matters is that it returns real data the LLM couldn't know on its own, and that if anything goes wrong, it returns a message instead of crashing, so the LLM can try another town. It asks for °F and mph because the towns are real places in the US, unlike the made-up °C temperatures in the Intro.

```python
import requests                         # to ask a real weather service

def get_forecast(town):                 # TOOL: the real forecast, from Open-Meteo
    try:
        found = requests.get("https://geocoding-api.open-meteo.com/v1/search", timeout=10,
                             params={"name": town, "count": 1}).json().get("results")
        if not found:
            return f"{town}: not found"
        place = found[0]
        days = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "daily": "temperature_2m_max,precipitation_probability_max,wind_speed_10m_max",
            "forecast_days": 3, "timezone": "auto",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        }).json()["daily"]
        return f"{place['name']}, {place.get('admin1', '')}: {days}"
    except Exception:                   # if anything goes wrong, tell the LLM
        return f"{town}: the weather service didn't answer"
```

Then the rest of the agent: the goal, the context, the brain and the loop, the same parts as in the Intro.

```python
from google.colab import ai             # Colab's built-in LLM: free, no API key

# GOAL: any request, in plain English
goal = "I'm in Boston. Find me the best beach day in the next 3 days, within a 2-hour drive."

def make_prompt(notes):                 # CONTEXT: the goal plus the notes
    return f"""Goal: {goal}
You can look up the 3-day forecast for one town at a time.
Forecasts give highs in °F, chance of rain in %, and wind in mph.
Forecasts you've looked up so far:
{notes}
If you have enough to decide, reply: ANSWER, then your advice in two sentences.
Otherwise reply: CHECK, then one town and its state, like: CHECK Hampton Beach, NH"""

def brain(prompt):                      # BRAIN: the LLM picks a town, or answers
    reply = ai.generate_text(prompt).strip()      # the LLM call
    print("LLM:", reply)
    return reply.replace("*", "")       # drop any **bold** the LLM adds

notes = ""                              # notes: every forecast found so far
for step in range(6):                   # LOOP: decide, act, remember (6 calls max)
    reply = brain(make_prompt(notes))
    if reply.upper().startswith("ANSWER"):
        break
    town = reply[5:].strip(" :.")       # the town after the word CHECK
    forecast = get_forecast(town)       # the tool from the cell above
    print(forecast)
    notes += forecast + "\n"
if not reply.upper().startswith("ANSWER"):
    print("No answer after 6 LLM calls. Try running it again.")
```

One run, from November 29, 2026; yours will differ, because the weather changes every day:

```text
LLM: CHECK Hampton Beach, NH
Hampton Beach, New Hampshire: {'time': ['2026-11-29', '2026-11-30', '2026-12-01'], 'temperature_2m_max': [55.4, 55.2, 40.1], 'precipitation_probability_max': [1, 95, 0], 'wind_speed_10m_max': [8.9, 17.1, 13.5]}
LLM: CHECK Newport, RI
Newport, Rhode Island: {'time': ['2026-11-29', '2026-11-30', '2026-12-01'], 'temperature_2m_max': [55.1, 56.3, 42.4], 'precipitation_probability_max': [1, 100, 0], 'wind_speed_10m_max': [12.5, 22.5, 10.9]}
LLM: ANSWER The best beach day is Sunday, November 29th, which offers mild temperatures in the mid-50s, sunny/dry conditions, and light winds across the region. Head to Hampton Beach, New Hampshire, where you'll find the calmest conditions with a high of 55°F and winds under 9 mph before heavy rain moves in on Monday.
```

In this run, the LLM checked Hampton Beach and Newport, then picked Hampton Beach on Sunday for its lighter wind and warned that heavy rain was coming on Monday. It also called Sunday sunny, which the forecast never said: the tool doesn't report sunshine at all.

| # | Part | In the code |
|---|---|---|
| 1 | Goal | `goal` is a request in plain English. Change the sentence and the agent does a different job |
| 2 | Tool | `get_forecast` finds a town on the map, then gets its real 3-day forecast from Open-Meteo |
| 3 | Context (goal + notes) | `make_prompt` puts the goal and every forecast found so far into one prompt |
| 4 | Brain (the LLM) | `brain` sends the prompt to the LLM, which picks the next town to check or writes its advice |
| 5 | Loop | Checks towns until the LLM is ready to answer, or stops after 6 LLM calls and says so |

## 3. Try it yourself

Change the goal and run the agent cell again. You don't need to change any other code.

- Add "It has to be at least 75 °F." to the goal. What does the agent say now, and how many towns did it check before deciding?
- Plan something else: "I'm in Denver. Find me the best day for a hike in the next 3 days, within a 2-hour drive."
- Write a request for your own town and your own plans.
- Challenge: Open-Meteo also has `uv_index_max` and `sunset`. Add one to the tool's `daily` list, run the tool cell again, then ask the agent for a sunset walk.

## 4. Why this needs an LLM

| # | Job | Who does it |
|---|---|---|
| 1 | Understand a request in plain English | The LLM |
| 2 | Think of places that fit, like beach towns near Boston | The LLM |
| 3 | Know this week's weather | The tool |
| 4 | Weigh temperature, rain and wind, and explain the pick | The LLM |
| 5 | Keep the notes and run the loop | Plain Python |

In the Intro, the LLM replaced an `if` statement. Here it does the parts code can't do, and the tool does the part the LLM can't do. Real agents are built the same way, from chatbots that search the web to coding agents that run tests.

The LLM can still be wrong. In the run above, it called Sunday sunny with no sunshine data. In one test with the 75 °F goal, it checked a single town and then said nowhere within two hours would reach 75 °F. It also guesses drive times from what it learned, not from a map. A real trip planner would add tools for driving times and sunshine, and you'd still read its advice with care.

---

## Running the workshop

A suggested plan for about 25 minutes:

| # | Time | Section | Notes |
|---|---|---|---|
| 1 | 0:00 | 1. A real job for an agent | Show the one-liner, then ask how a person would plan the beach day |
| 2 | 0:05 | 2. The agent | Everyone runs both cells; compare the towns and the advice on different screens |
| 3 | 0:12 | 3. Try it yourself | Students write their own requests; share the best and worst answers |
| 4 | 0:22 | 4. Why this needs an LLM | Who does what, and where the agent can go wrong, then questions |

- The notebook uses Colab's built-in LLM (`google.colab.ai`), so it only runs in Colab, and each student needs to be signed in to a Google account.
- Before the workshop, do a dry run on a student's school Google account. School accounts can block Colab or its LLM, so have personal accounts ready as a backup.
- The first time students run a cell, Colab warns that the notebook wasn't written by Google. Tell them to click **Run anyway**.
- The weather service is free and needs no key. It allows up to 10,000 calls a day, and a whole workshop uses a few hundred. If it's slow, the tool stops waiting after 10 seconds and the LLM moves on.

---

## Further reading

- Anthropic (2024). [Building effective agents](https://www.anthropic.com/research/building-effective-agents). When to use an agent, and the patterns real ones are built from.
- Yao et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). *ICLR.* The decide, act, observe loop with a language model as the brain.

---
*Tutorial produced as part of the ABRHS Research Club workshop series. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).*
