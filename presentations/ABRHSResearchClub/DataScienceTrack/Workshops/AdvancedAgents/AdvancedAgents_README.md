<div align="center">

<h1>Advanced AI Agents: Pick the Right Tool</h1>

<p><em>The next step after Intro to AI Agents: give the agent a second tool and watch the LLM pick which one to use, in about 40 lines of Python.<br>
Runs in Colab with its built-in LLM: free, no API key and no installs.</em></p>

<img src="assets/agent_tools.png" width="760" alt="The agent loop with two tools: the goal, the tools and the notes form the context, the LLM picks a tool and a city, the tool answers, the notes remember it, and the loop repeats until the LLM answers"/>

<p><a href="https://colab.research.google.com/github/Mateiio/GenerativeShift/blob/main/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/notebook/AdvancedAgents_Workshop_ABRHS_ResearchClub.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> <a href="https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/AdvancedAgents_Workshop_ABRHS_ResearchClub.html"><img src="https://img.shields.io/badge/Open-web%20page-2563eb" alt="Open the web page"/></a></p>

</div>

---

> **Do the intro first.** This workshop builds on the agent from [Intro to AI Agents](../IntroToAgents): the same five parts, with an LLM as its brain.

## Contents

| # | Section | Topic |
|---|---------|-------|
| 1 | [A harder goal](#1-a-harder-goal) | Why one tool isn't enough anymore |
| 2 | [The agent](#2-the-agent) | The whole two-tool agent in one cell |
| 3 | [Try it yourself](#3-try-it-yourself) | Change it, then add a third tool |
| 4 | [Tools in real AI agents](#4-tools-in-real-ai-agents) | How a language model picks its tools |

> **Files in this folder**
>
> - `notebook/AdvancedAgents_Workshop_ABRHS_ResearchClub.ipynb`: the notebook (runs in Colab)
> - `AdvancedAgents_Workshop_ABRHS_ResearchClub.html`: a standalone version for reading or projecting ([view it online](https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/AdvancedAgents/AdvancedAgents_Workshop_ABRHS_ResearchClub.html))
> - `AdvancedAgents_README.md`: this file
> - `AdvancedAgents_Workshop_Flier_ABRHS_ResearchClub.md`: the workshop flier
> - `assets/`: the two-tool loop diagram

---

## 1. A harder goal

The new goal: **find a city on our list that's at least 25 °C and dry, so we can go to the beach.** The temperature alone can't answer that, so the agent gets a second tool that says whether a city is rainy or dry. Each step, the LLM now decides which city to look at and which tool to use on it.

## 2. The agent

```python
from google.colab import ai             # Colab's built-in LLM: free, no API key

goal = "Find a city that's at least 25 °C and dry today, so we can go to the beach."  # GOAL
cities = ["Boston", "Miami", "Phoenix", "Denver"]
temperatures = {"Boston": 4, "Miami": 27, "Phoenix": 31, "Denver": -3}
rain = {"Boston": "dry", "Miami": "rainy", "Phoenix": "dry", "Denver": "dry"}

def get_temperature(city):              # TOOL 1: looks up the temperature
    return temperatures[city]

def get_rain(city):                     # TOOL 2: looks up rainy or dry
    return rain[city]

def make_prompt(temps, rains):          # CONTEXT: the goal, the tools and the notes
    return f"""Goal: {goal}
Cities you can check: {cities}
Tools you can use:
get_temperature CITY tells you the temperature in that city.
get_rain CITY tells you whether it's rainy or dry in that city.
Temperatures you've looked up so far: {temps}
Rain you've looked up so far: {rains}
If a city you've looked up meets the goal, reply: answer CITY
Otherwise reply with one tool and one city, like: get_temperature Boston
Reply with exactly two words."""

def brain(prompt):                      # BRAIN: the LLM picks a tool, or answers
    reply = ai.generate_text(prompt).strip()      # the LLM call
    print("LLM:", reply)
    action, city = reply.strip(".").split()[:2]   # first two words, no final period
    return action.lower(), city

temps = {}                              # notes: temperatures found so far
rains = {}                              # notes: rain found so far
for step in range(10):                  # LOOP: decide, act, remember (at most 10 LLM calls)
    action, city = brain(make_prompt(temps, rains))
    if action == "answer":
        print("Go to", city)
        break
    if action == "get_temperature":
        temps[city] = get_temperature(city)
        print(city, "is", temps[city], "°C")
    if action == "get_rain":
        rains[city] = get_rain(city)
        print(city, "is", rains[city])
```

One run; yours may differ:

```text
LLM: get_temperature Miami
Miami is 27 °C
LLM: get_rain Miami
Miami is rainy
LLM: get_temperature Phoenix
Phoenix is 31 °C
LLM: get_rain Phoenix
Phoenix is dry
LLM: answer Phoenix
Go to Phoenix
```

In this run, the LLM checked the rain only in Miami and Phoenix, the two cities warm enough to matter, and it never looked at Boston or Denver.

| # | Part | In the code |
|---|---|---|
| 1 | Goal | `goal` asks for a city that's warm and dry |
| 2 | Tools | `get_temperature` and `get_rain`, one question each |
| 3 | Context (goal + notes) | `make_prompt` puts the goal, one line about each tool, and the notes (`temps` and `rains`) into one prompt |
| 4 | Brain (the LLM) | `brain` sends the prompt to the LLM and reads the tool and city it names, or its answer |
| 5 | Loop | Runs whichever tool the LLM named, records the result in the right notes, and stops when the LLM answers or after 10 calls |

## 3. Try it yourself

- Make Miami `"dry"`. Where does the agent send you now?
- Run it a few times. Does the LLM ever check the rain in a city that's too cold?
- Challenge: add a third tool, `get_wind(city)`, so the beach city also has to be calm. It needs a function, a line in the prompt's list of tools, its own notes, and a branch in the loop.

## 4. Tools in real AI agents

Our LLM knows its two tools only from the two lines that describe them in the prompt. Real agents work the same way: each tool comes with a short description, the model picks one by name from the goal and what's already in the notes, and code runs it. Real agents often have dozens of tools, and picking the right one is a big part of what makes them useful.

---

## Running the workshop

A suggested plan for about 25 minutes:

| # | Time | Section | Notes |
|---|---|---|---|
| 1 | 0:00 | 1. A harder goal | Ask why the Intro agent can't answer the new goal |
| 2 | 0:05 | 2. The agent | Everyone runs the cell; compare which tools the LLM picked on different screens |
| 3 | 0:12 | 3. Try it yourself | The third-tool challenge is the main activity |
| 4 | 0:22 | 4. Tools in real AI agents | How a model picks tools, then questions |

- The notebook uses Colab's built-in LLM (`google.colab.ai`), so it only runs in Colab, and each student needs to be signed in to a Google account.
- Before the workshop, do a dry run on a student's school Google account. School accounts can block Colab or its LLM, so have personal accounts ready as a backup.
- The first time students run a cell, Colab warns that the notebook wasn't written by Google. Tell them to click **Run anyway**.

---

## Further reading

- Anthropic (2024). [Building effective agents](https://www.anthropic.com/research/building-effective-agents). When to use an agent, and the patterns real ones are built from.
- Yao et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). *ICLR.* The decide, act, observe loop with a language model as the brain.

---
*Tutorial produced as part of the ABRHS Research Club workshop series. The weather is invented for teaching.*
