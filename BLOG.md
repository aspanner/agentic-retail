# When Your Shopping Agent Negotiates Better Than You Do

Retail is about to get weird. Not weird in the metaverse-avatar-buying-virtual-sneakers sense, but in the practical, money-saving, "why was I ever doing this myself" sense. We built a demo to show what that looks like.

**Agentic Retail** is a multi-agent system where LLM-powered agents shop on your behalf — searching across stores, comparing prices, respecting your dietary restrictions and style preferences, and negotiating with store agents in real time. It's not a concept deck. It runs. You can watch two AI agents haggle over the price of quinoa.

Here's what each piece of the demo tells us about where retail is headed.

---

## The Personal Shopper That Actually Knows You

**Tab 1: Shopping Agent**

You type "plan my groceries for the week" and an LLM agent goes to work. It searches three stores, filters out anything with tree nuts (you're allergic), checks if quinoa is going on sale this week (it is — wait three days), and recommends the cheapest organic option across stores. It does this through tool calling — the LLM decides which store to search, what to compare, and whether to negotiate, then executes those actions in a loop until it has an answer.

**The retail future:** Every customer gets a personal shopping agent that knows their preferences, allergies, budget, and schedule. Not a recommendation engine that shows you ads for things you already bought. An agent that acts on your behalf, with your constraints, across every retailer simultaneously. The store that can't serve this agent loses the sale.

---

## Browsing Without the Browsing

**Tab 2: Visual Shopping / Tab 3: Numbers Shopping**

Two ways to look at the same 69 products across three stores. The visual tab shows product cards with badges (Organic, Local, Gluten-Free) and cross-store price comparison bars. The numbers tab shows the same data as sortable tables with cost, margin percentage, and promotion calendars. Both feed the same cart.

**The retail future:** The storefront becomes an API. Customers — or their agents — will consume product catalogs in whatever format suits them: visual browsing, structured data, or raw API calls. Retailers who only offer a website with a search bar are offering a horse-drawn carriage in the age of the automobile. The competitive advantage shifts from "prettiest website" to "richest, most queryable product data."

---

## The Store That Argues Back

**Tab 4: Autonomous Negotiation**

Two LLM agents — a buyer and a shop — negotiate price across multiple rounds. The buyer opens aggressively near the competitor's price. The shop counters, using a strategy you can configure: competitive stores match aggressively and throw in free delivery; premium stores emphasize quality and offer a recipe card instead of a discount; relationship-focused stores offer early access to new collections.

The shop agent has hard constraints it can never violate (never sell below 3% above cost) but uses the LLM to craft natural counter-offers within those guardrails. You can watch the full transcript unfold, round by round, with per-turn latency.

**The retail future:** Dynamic, personalized pricing negotiated between agents in milliseconds. Every transaction becomes a micro-negotiation where the store's AI weighs inventory pressure, margin targets, and customer lifetime value against the buyer's agent, who knows exactly what the competitor charges. Fixed sticker prices become a historical artifact, like fixed taxi fares before Uber. The question isn't whether this happens — it's whether the negotiation is transparent or opaque.

---

## Measuring What Matters

**Tab 5: Evaluation Harness**

Five predefined scenarios run the full agent pipeline with instrumented LLM calls, logging everything to MLflow: wall time, token counts, cost per agent role, time to first token, tool call breakdown, negotiation savings, and shop margins per item. You can swap models, change negotiation strategies, and compare results across runs.

**The retail future:** Retail AI isn't a "deploy and forget" feature. It's a system that needs continuous evaluation. How much did the buyer agent save? How much margin did the shop give away? Was the negotiation outcome fair? Did the agent respect the customer's constraints? These aren't hypothetical questions — they're metrics you can track per transaction, per model, per strategy. The retailers who win will be the ones who measure their AI like they measure their supply chain: relentlessly, in production, with real numbers.

---

## What We Actually Built

Three stores with realistic catalogs and margins. Two customer profiles with distinct preferences. Semantic search using embedding vectors so the agent finds "smoothie ingredients" even though no product is literally named that. A hybrid negotiation engine where business rules enforce the floor and an LLM handles the conversation. All of it logged, all of it measurable, all of it running as a single Python process with no GPUs required.

The models run on shared infrastructure (LiteLLM on OpenShift, routing to Qwen3, DeepSeek-R1, and Llama Scout). The entire system talks to them over standard OpenAI-compatible API calls. Swap the endpoint and you're running on local vLLM, RHEL AI, or any other backend.

**The code is the argument.** Not a slide saying "imagine if AI could negotiate prices." An actual system where it does, where you can measure the outcome, and where the store's margin report tells you whether it was a good deal for both sides.

---

*The demo is at [github.com/aspanner/agentic-retail](https://github.com/aspanner/agentic-retail) ([detailed walkthrough](https://github.com/aspanner/agentic-retail/blob/main/AGENTIC_RETAIL_DEMO.md)). Run `pip install -r requirements.txt`, add your API keys, and start shopping. Or rather, start watching your agent shop for you.*
