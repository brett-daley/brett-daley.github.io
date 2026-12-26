---
title: The Five Stages of AI Adoption
description: Denial, Distrust, Micromanagement, Acceptance, Symbiosis.
bibtex_key: daley2026five
bibtex_title: The Five Stages of {AI} Adoption
---

Based on unscientific empirical evidence, I hypothesize there to be five stages of AI adoption:

1. Denial
2. Distrust
3. Micromanagement
4. Acceptance
5. Symbiosis

Why five? Because.

I do think there is some truth to the above list.
I experienced these stages myself, and my conversations with others suggest a common pattern in how *technical* people like scientists and engineers gradually integrate AI tools into their work:
first with skepticism, eventually with enthusiasm.

## 1. Denial

You don't get the hype around generative AI.
Maybe you generated a haiku once with ChatGPT or something.
It was pretty neat, but it's not like it was actually *thinking*.
It's just next-token prediction!
And what about the plagiarism concerns?
You wouldn't be caught dead passing off this slop as your own writing.

**The bottleneck:** Your creativity.

## 2. Distrust

You reluctantly see some value in AI—albeit limited.
You have to admit, it's pretty useful for checking spelling and grammar.
But, come on, a trillion-dollar industry?
Get real.

At this stage, you interact with AI through a chat box.
"Fix the typos."
"Find the bug in this code."
"How do I make this LaTeX compile?"
Your mental model for AI is a fancy search engine.
Hey, it beats scouring Stack Overflow or Wikipedia like in the old days.
This is kind of nice.

Maybe we're not in a bubble after all, but this isn't the next Industrial Revolution either.

**The bottleneck:** Ctrl+C, Alt+Tab, Ctrl+V.

## 3. Micromanagement

All that copying and pasting is slowing you down.
Maybe it's alright if AI does the typing—as long as you stay in full control, of course.
If you proofread and edit everything before submitting, then it's still *technically* your writing, right?

You start experimenting with an AI copilot and give it a little editing freedom.
Not too much—you don't want it to accidentally `rm -rf` your project.
Everything is backed up, just in case.

Surprisingly, the AI has the occasional decent suggestion.
Fine, you can entertain its advice once in a while, but you always make the final call.
You're the boss.

**The bottleneck:** Re-explaining your context every session.

## 4. Acceptance

You've been working with AI for a while now.
You're on a first-name basis with Claude.
You two are almost like work colleagues—maybe even acquaintances.
You spend more time together than with your actual friends.

You recognize AI is just another tool in the toolbox.
It has its own strengths and weaknesses.
Crucially, its strengths are non-overlapping with yours.
Collaboration only makes you better.

At this point, you're running an agent harness to control your machine with MCP tools and command-line utilities.
For the first time, it feels like your computer actually understands you.
This is what virtual assistants should have been all along.
You've started scaling out to five or more sessions at a time.
It's a productivity cheat code.

You stop reading every line the AI writes.
Source code and rough drafts are just implementation details—a means to an end.
You only care about the final product.
You're doing less and getting more done than ever.

**The bottleneck:** Giving each agent explicit feedback until its output meets your standards.

## 5. Symbiosis

You have come to terms with the fact that AI will surpass human intelligence in many domains, and already has in several.
Like, the f\*cking Riemann Hypothesis was solved.
And you were using AI to write haikus in Stage 1.

You have fully optimized your context;
it updates itself now.
You don't review your code anymore.
You don't even remember what IDE stands for.

Your taste has been externalized.
Agents turn your bad prompts into good ones.
You merely think ideas into existence.
You have merged with the machine.

This is the ultimate stage, and it doesn't have a definite end.
Agent teams, loops, graphs.
These have been available for a while; you just needed to learn to embrace them.
What really changed is your mindset.

**The bottleneck:** Your creativity (and your token limit).

## 6. Slopaholism

Beware the optional sixth stage: [slopaholism](https://blog.thomas.jiralerspong.com/p/chasing-the-karpathy-peak).
When you think you've achieved symbiosis, make sure you actually have.

**The bottleneck:** An honest look in the mirror.

## Conclusion

This post was inspired by my own AI adoption, which largely followed the five stages:

- **Denial (2022–2024):** I was focused on my RL PhD at the University of Alberta, and I generally dismissed LLM progress as "NLP research."
- **Distrust (early 2025):** [Prabhat Nagarajan](https://prabhatnagarajan.com/) showed me the first killer use case while we were working on [Regularized Dueling Q-learning](https://arxiv.org/abs/2507.09523): pasting buggy PyTorch code into ChatGPT, which would usually fix it.
- **Micromanagement (late 2025):** I joined Meta and began using coding assistants, but the models couldn't yet one-shot large tasks, so I still edited and reviewed a lot by hand.
- **Acceptance (early 2026):** I moved from an in-editor copilot to Claude Code in the terminal, asynchronously messaging instances on my server. I couldn't see the code anymore, so I finally learned to let go.
- **Symbiosis (late 2026):** Only recently did I shift from reviewing AI outputs to defining my success criteria and taste up front, so overnight loops can build and verify software without my input.

My timeline also tracked how much the models improved over those years.
Someone starting today doesn't have to wait for the technology to catch up.

Not everyone follows this path, either.
Non-technical people seem to adopt AI much faster.
In essence, they skip Stage 3.
This makes sense; you can't micromanage something you don't understand—hence the classic vibe coder archetype.

However, I also question whether it is possible for a vibe coder to reach Stage 5.
To achieve true symbiosis, you must become acutely aware of AI's limitations.
Building effective agentic systems requires a relatively deep understanding of context management, command-line tools, unit tests, and design trade-offs.
At that point, are you even vibe coding anymore?

The space of possibilities is vast.
We haven't fully tapped the current models.
Even if they stopped improving—and they obviously won't—there are probably agentic engineering paradigms we haven't discovered yet.
This is one of the most exciting things about the field right now.
The right workflow tailored to you can 10x your productivity; you just need to have fun finding it.

**The bottleneck:** ?
