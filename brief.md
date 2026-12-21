# Project 05: GEO/AEO visibility engine

## The situation

More and more shoppers ask ChatGPT, Perplexity, Gemini or Google's AI Overviews things like *"best shampoo for hair fall in India"* or *"is rosemary oil actually good for hair growth?"* instead of scrolling through search results. If a brand isn't in those AI answers, it loses the customer before they ever see a store.

Pilgrim's brand team has three questions they can't answer today:

1. **What are people actually asking** about our categories, in their own words, on Reddit and other forums?
2. **What content should we create** so AI assistants are more likely to mention and cite us?
3. **Is it working?** How often are we mentioned in AI answers compared with competitors, and is that going up or down?

## Terms in plain words

- **GEO / AEO** (generative / answer engine optimisation): getting a brand to appear in AI-generated answers, the way SEO does for search results.
- **Signal:** a real question, complaint or recommendation people post online.
- **Share of voice:** out of all AI answers to a fixed set of questions, how often each brand is mentioned or cited.

## The outcome we want

An **ongoing system**, not a one-off report, that every week tells the brand team:

- the recurring questions and pain points in a category, grouped and ranked by how often and how recently they come up, with links to the source discussions,
- which of those questions Pilgrim should create content for, and a draft for the top ones (an FAQ, a blog section, a comparison) that answers the real question and points to the source threads,
- Pilgrim's share of voice in AI answers against competitors, over time, for a fixed set of buyer questions, and which sources the AI models cite.

## What we give you

- **Category:** hair fall and hair growth.
- **Brand:** Pilgrim (discoverpilgrim.com). Pick the relevant product pages yourself.
- **Competitors to track:** Minimalist, Mamaearth, The Derma Co, Plum, WOW Skin Science.
- **Where to look:** Reddit is the obvious start (for example r/IndianSkincareAddicts, r/HaircareScience, r/IndianBeautyDeals). You may add other public sources.

How to get the data (within each platform's rules, ideally for free), which AI models to measure, how to group questions and how often to run are your decisions.

## Required output

Besides your live dashboard, commit to your repo under `output/`:

- `questions.csv`: the top 30 question groups: `group_id, question, mentions, latest_date, example_urls`.
- `share_of_voice.csv`: one row per run, per model and brand: `run_date, model, brand, answers_mentioning, total_questions`.
- `content/`: your 3 best content drafts, in markdown.

## How we'll test it

- We'll check it **runs on a schedule by itself**, and that a second run adds new data instead of duplicating old data.
- A brand manager will read your question groups and judge whether they're real, distinct and worth acting on.
- We'll rerun your share-of-voice measurement and check the method makes sense and gives stable results.
- We'll read your content drafts: do they answer a real question from the data, and would a brand team publish them?

## Limits

- Use official APIs or access the platform allows. No logging in as a user to scrape.
- Content drafts must not make medical claims (for example "cures hair fall" or "regrows hair").
