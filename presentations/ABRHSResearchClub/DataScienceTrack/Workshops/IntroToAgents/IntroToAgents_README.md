<div align="center">

<h1>Intro to AI Agents: Build the Simplest One</h1>

<p><em>A first look at AI agents: the simplest one there is, with an LLM as its brain, in about 25 lines of Python.<br>
Runs in Colab with its built-in LLM: free, no API key and no installs.</em></p>

<img src="assets/agent_loop.png" width="760" alt="The agent loop: the goal and the notes form the context, the LLM reads it and decides, the tool looks up a temperature, the notes remember it, and the loop repeats until the LLM answers"/>

<p><a href="https://colab.research.google.com/github/Mateiio/GenerativeShift/blob/main/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/IntroToAgents/notebook/IntroToAgents_Workshop_ABRHS_ResearchClub.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> <a href="https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/IntroToAgents/IntroToAgents_Workshop_ABRHS_ResearchClub.html"><img src="https://img.shields.io/badge/Open-web%20page-2563eb" alt="Open the web page"/></a></p>

</div>

---

## Contents

| # | Section | Topic |
|---|---------|-------|
| 1 | [What is an agent?](#1-what-is-an-agent) | The goal, the five parts of an agent, and the LLM as its brain |
| 2 | [The agent](#2-the-agent) | The whole agent in one cell |
| 3 | [Try it yourself](#3-try-it-yourself) | Change it and watch what the LLM does |
| 4 | [What the LLM actually does](#4-what-the-llm-actually-does) | The model decides, code does the work, and why the answers change |

> **Files in this folder**
>
> - `notebook/IntroToAgents_Workshop_ABRHS_ResearchClub.ipynb`: the notebook (runs in Colab)
> - `IntroToAgents_Workshop_ABRHS_ResearchClub.html`: a standalone version for reading or projecting ([view it online](https://mateiio.github.io/GenerativeShift/presentations/ABRHSResearchClub/DataScienceTrack/Workshops/IntroToAgents/IntroToAgents_Workshop_ABRHS_ResearchClub.html))
> - `IntroToAgents_README.md`: this file
> - `IntroToAgents_Workshop_Flier_ABRHS_ResearchClub.md`: the workshop flier
> - `assets/`: the agent loop diagram

---

## 1. What is an agent?

An agent works toward a goal in a loop. Ours has one goal: **find a city on our list that's at least 25 °C today, so we can go to the beach.** It checks cities one at a time and decides after each one whether it's done. For that it needs five parts: a **goal**, a **tool**, a **context** (the goal plus its notes on what it has found so far), a **brain** and a **loop**. The brain is an **LLM**: each time around the loop, the agent sends it the context and asks what to do next.

## 2. The agent

```python
from google.colab import ai             # Colab's built-in LLM: free, no API key

goal = "Find a city that's at least 25 °C today, so we can go to the beach."  # GOAL
cities = ["Boston", "Seattle", "Miami", "Denver"]
temperatures = {"Boston": 4, "Seattle": 9, "Miami": 27, "Denver": -3}

def get_temperature(city):              # TOOL: looks something up
    return temperatures[city]

def make_prompt(notes):                 # CONTEXT: the goal plus the notes, in one prompt
    return f"""Goal: {goal}
Cities you can check: {cities}
Temperatures you've looked up so far: {notes}
If one of them meets the goal, reply: answer CITY
Otherwise reply: check CITY, picking a city you haven't looked up yet.
Reply with exactly two words, like: check Boston"""

def brain(prompt):                      # BRAIN: the LLM reads the prompt and decides
    reply = ai.generate_text(prompt).strip()      # the LLM call
    print("LLM:", reply)
    action, city = reply.strip(".").split()[:2]   # first two words, no final period
    return action.lower(), city

notes = {}                              # notes: what the agent has found so far
for step in range(10):                  # LOOP: decide, act, remember (at most 10 LLM calls)
    action, city = brain(make_prompt(notes))
    if action == "answer":
        print("Go to", city)
        break
    notes[city] = get_temperature(city)
    print(city, "is", notes[city], "°C")
```

One run; yours may differ:

```text
LLM: check Miami
Miami is 27 °C
LLM: answer Miami
Go to Miami
```

Each time around the loop, `make_prompt` puts the goal and the notes into one prompt, and `brain` sends it to the LLM. The LLM replies with its decision, like `check Miami` or `answer Miami`. Everything else is plain Python.

| # | Part | In the code |
|---|---|---|
| 1 | Goal | `goal` says what the agent is working toward. It's the only place the 25 appears |
| 2 | Tool | `get_temperature` looks up one city |
| 3 | Context (goal + notes) | `make_prompt` puts the goal and `notes`, every temperature found so far, into one prompt |
| 4 | Brain (the LLM) | `brain` sends the prompt to the LLM and reads the first two words of its reply |
| 5 | Loop | Asks the brain, uses the tool, adds the result to `notes`, and stops when the LLM answers or after 10 calls |

LLMs don't always follow a format exactly, so `brain` keeps only the first two words of the reply, drops a final period and ignores capital letters.

## 3. Try it yourself

- Run it a few times. Does the LLM always check the cities in the same order?
- In `temperatures`, make Miami `12` and Boston `26`. Which city does the LLM check first, and where does it send you?
- Add `"Phoenix"` to `cities` and `"Phoenix": 31` to `temperatures`. Which city does the LLM check first?

## 4. What the LLM actually does

The LLM never looks anything up. It only reads the prompt and writes two words back. The Python code runs the tool, keeps the notes and runs the loop. Every AI agent works this way, from this one to the ones behind ChatGPT and Claude: the model decides, and code does the work.

**Why do its answers change?** Within one run, it's the same LLM every step, but the prompt is new each time: every temperature the agent finds goes into the notes, so the LLM is answering a different question. Between runs, the prompts start out the same, but the LLM picks its words with some randomness, so two runs can check different cities.

---

## Running the workshop

A suggested plan for about 25 minutes:

| # | Time | Section | Notes |
|---|---|---|---|
| 1 | 0:00 | 1. What is an agent? | Read the goal together; ask how a person would solve it |
| 2 | 0:05 | 2. The agent | Everyone runs the cell; compare what the LLM decided on different screens |
| 3 | 0:12 | 3. Try it yourself | Runs can differ, which makes a good discussion |
| 4 | 0:20 | 4. What the LLM actually does | Who does what in an agent, and why the answers change, then questions |

- The notebook uses Colab's built-in LLM (`google.colab.ai`), so it only runs in Colab, and each student needs to be signed in to a Google account.
- Before the workshop, do a dry run on a student's school Google account. School accounts can block Colab or its LLM, so have personal accounts ready as a backup.
- The first time students run a cell, Colab warns that the notebook wasn't written by Google. Tell them to click **Run anyway**.

---

## Further reading

- Anthropic (2024). [Building effective agents](https://www.anthropic.com/research/building-effective-agents). When to use an agent, and the patterns real ones are built from.
- Yao et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). *ICLR.* The decide, act, observe loop with a language model as the brain.

---
*Tutorial produced as part of the ABRHS Research Club workshop series. The temperatures are invented for teaching.*
