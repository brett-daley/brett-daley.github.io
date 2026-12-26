---
title: My Beef with an Nvidia Research Scientist
description: Don't post your preprint online if you aren't ready to discuss it.
bibtex_key: daley2026beef
bibtex_title: My Beef with an {Nvidia} Research Scientist
---

On December 17, I got into a public spat on X with Jian Hu, a research scientist at Nvidia.
I asked a question—_apparently inflammatory_—regarding the novelty of his new preprint.
You might have already seen it, because [it went viral](https://x.com/brettdaleyai/status/2133772650984190135).
How viral? ⬇️

![Bar chart of daily X impressions, near zero in early December and spiking to 80,319 on Friday, December 18]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/impressions.jpg' | relative_url }}){: .centered width="500"}

My virtually unknown, 2-week-old X account skyrocketed to over 100,000 total impressions, producing this RSI-like curve.
The people do love a bit of drama.

My specific concern was with the perceived novelty of "removing clipping" from PPO in favor of a KL-penalized objective that dates back ~10 years to the TRPO/PPO papers.
The preprint presents it in a misleading way, and the hype on X suggested that readers were taking it as new.

I have served as an Area Chair for RLC and an Action Editor for RLJ.
I have also received two reviewer awards at ICML.
When I see words being twisted to embellish the perceived novelty of a paper, I don't hesitate to call it out.
It's what I do.

I thought we could have a respectful conversation about my concern and how to remedy it with a simple clarification, but ultimately the lead author got defensive and blocked me.
That's when I posted the story on X, and it exploded.

Since I'm still blocked, I wanted to write this blog post to defend my position and to explore the themes behind the public's response.
My comment incited a rather polarized reaction, with many sympathizers and critics, which makes me suspect I exposed a rift between two ideological factions.

So, how did this nerdy version of _8 Mile_ play out?
Read on.

## Isn't This Just Section 4 of the PPO Paper?

The preprint (posted to arXiv on December 17) proposes REINFORCE-K, a variant of REINFORCE [(Williams, 1992)](https://link.springer.com/article/10.1007/BF00992696) aimed at the asynchronous RL post-training setting.
The announcement appeared on my X feed that same day because someone else quoted it with a declaration to the effect of _"PPO clipping was removed!"_
PPO is the popular actor-critic method by [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347), now commonly used for LLM training.

I thought the no-clipping PPO claim sounded tenuous.
I had a vague memory that Schulman et al. also tested a soft KL-penalized version of PPO, but favored clipping because it performed better.
That would mean that replacing clipping with a KL penalty yields an already-documented PPO variant, not a new algorithm.

Indeed, I checked the paper and confirmed that PPO's equation&nbsp;(8) matches REINFORCE-K's equation&nbsp;(6) in Section 3.
There is no PPO citation nearby.
So, I posted [a reply](https://x.com/brettdaleyai/status/2133468515831332917) with these now-infamous words:

> "Isn't this just Section 4 of the PPO paper?"

To be clear, I was referring specifically to the KL-penalized objective, not the whole paper.
I didn't check the other algorithmic details because they were beyond the scope of my question.

The lead author, Jian Hu, replied a few hours later.
His response:

> "The biggest difference is that we constrain the KL divergence between the training and inference engines. Unlike traditional PPO, which relies on clipping, we are actually against using clip."

OK.
This seemed to confirm my suspicion.
Hu's own preprint mentions the KL-penalized PPO variant, so the word "traditional" was doing a lot of work there.
I felt it downplayed the strong connection to PPO's history.

Remember, we're discussing LLM post-training here.
The training and inference engines are essentially the LLM-rollout equivalents of target and behavior policies, respectively, in the classic off-policy nomenclature.
Whenever these policies produce different action probabilities—**regardless of the reason**—we find ourselves in an off-policy RL setting.
And although PPO is commonly labeled an "on-policy method," I tend to agree with the perspective [here](https://pdoom.org/research/ppo-is-off-policy/) that PPO is _de facto_ off-policy, because it reuses samples within each batch as the target policy drifts.

So, whether or not we're discussing LLMs, we have two policies (target and behavior), and off-policy RL principles apply.
Period.
This is the perspective I had coming into the discussion.
I therefore pushed back a bit: this isn't a new equation, and the paper should clearly state that.

More specifically, my concerns with [the version online during the thread](https://www.alphaxiv.org/abs/2612.reinforce-k-asynchronous-rlv4) were:

- Section 3, eponymously named "REINFORCE-K," introduces the KL-penalized objective in equation&nbsp;(6) with no citation to the PPO paper.
- Section 3 also clearly pitches REINFORCE-K as an incremental PPO improvement, explicitly referencing clipping: "In a PPO or GRPO trainer such as verl, REINFORCE-K is a small change: remove the ratio clip, as in REINFORCE Zero, and add one term."
- _Four pages later_, in the related work (Section 4), the authors claim that "PPO's KL-penalized variant resembles our loss in form only." It's not a resemblance, though; it's the same objective with the KL direction reversed. "To resemble" means to look like or to be similar. This is not pedantry. This is the difference between honoring a past contribution and misleading readers into believing something is novel.

Algorithm 1 is "ten lines of PyTorch" according to the preprint, but only 6 of those lines are executed code.
See below.
Doesn't this look like PPO to you?

```python
def rk_loss(logp, logq, adv, mask, beta=1e-3):
    # logp, logq: [B, T] learner / engine log-probs
    # adv: [B, 1] reward minus group mean
    # mask: [B, T] 1 on tokens, 0 on padding
    log_w = (logp - logq).masked_fill(mask == 0, 0.0)
    pg = -adv * log_w.exp() * mask # unclipped IS
    kl = 0.5 * log_w ** 2 # reverse KL
    pg = (pg.sum(1) / mask.sum(1)).mean() # seq mean
    kl = kl.sum() / mask.sum() # token mean
    return pg + beta * kl
```

Think about how ridiculous this is for a moment.
Nvidia wrote a 12-page research paper analyzing 6 lines of PyTorch, and the main idea behind it is just the TRPO/PPO objective.

I see a familiar equation.
I point out the familiar equation.
All I ask for is transparency.

## The Thread

I was honestly expecting the authors to just concede that they borrowed the PPO objective and modified other training details to optimize it for asynchronous LLM training.
That would have been fine with me.
Just add a note in Section 3 about the connection to Schulman et al., and we could all move on with our lives.

Instead, Hu tried to dismiss my concerns.
The more I probed, the more I sensed that he was fighting to preserve some semblance of novelty behind the equation itself.
I have little patience for unclear or misleading science, so I didn't back down.
Hu eventually began targeting my own experience in an effort to discredit my views.

It went back and forth for a while.
Feel free to skip to [the next section](#analysis) if you've already seen it.

![I ask whether this is just Section 4 of the PPO paper; Hu says they are against clipping]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-1.jpg' | relative_url }}){: .centered width="450"}

![Hu argues that PPO's KL is a trust region, while REINFORCE-K's controls train-inference mismatch]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-2.jpg' | relative_url }}){: .centered width="450"}

![I ask whether the objectives are the same; Hu says I focus solely on mathematical equivalence]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-3.jpg' | relative_url }}){: .centered width="450"}

![I say the paper is misleading if they knew of the equation; Hu points to the related work]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-4.jpg' | relative_url }}){: .centered width="450"}

![Hu says I lack familiarity with modern LLM RL; I link my paper on off-policy learning]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-5.jpg' | relative_url }}){: .centered width="450"}

![I say there is just RL; Hu says what matters is solving new problems]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-6.jpg' | relative_url }}){: .centered width="450"}

![Hu sarcastically suggests retracting other papers; I question lowering academic standards]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-7.jpg' | relative_url }}){: .centered width="450"}

![Hu says the related work calls the formulas similar; I reply that it doesn't resemble PPO's loss, it is PPO's loss]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/thread-8.jpg' | relative_url }}){: .centered width="450"}

## Analysis

Hu's main arguments were:

- The KL penalty here addresses training-inference mismatch and is not a trust region.
    - **My take:** Mathematically, the two penalties are identical other than the chosen direction of the KL, owing to their common foundation in importance-sampled off-policy RL. Hu even acknowledged "the mathematical equivalence of the formulations." Yes, PPO's KL starts with zero gradient, but only because its data starts on-policy. With off-policy data, the same penalty has a nonzero gradient.
- Making the KL penalty work in a new setting is a contribution.
    - **My take:** I agree, and I never said I didn't.
- Stating that the objective is "similar" four pages later covers any concerns about misleading presentation.
    - **My take:** No. The citation belongs next to the equation.
- Other papers have done this too, so by my logic they should also be retracted.
    - **My take:** Straw man arguments are a very weak rhetorical tactic. I asked for a citation, not a retraction.

Hu blocked me after the last reply, so the thread ends there.

## Blocked

Now unable to reply, I wanted to raise awareness of what happened.
I therefore shared [the story on X](https://x.com/brettdaleyai/status/2133772650984190135) to warn others about the block and to resist the hype surrounding the paper.
At the time, I had about 30 followers on X, so I definitely did not expect it to go viral.
But viral it did go.

Social media reactions were polarized.
I was rapidly gaining new followers, but also receiving some condescending comments questioning my understanding of LLMs or scolding me for embarrassing myself.
The worst part was that I couldn't even respond directly to any of them.

I then learned through some of my new followers that Hu was still trying to justify blocking me by questioning my experience.
Thanks to my followers' replies, I received notifications and was able to screenshot two posts before Hu deleted them:

![Hu asks who would discuss LLM RL with someone who doesn't know about training-inference mismatch]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/after-block-1.jpg' | relative_url }}){: .centered width="450"}

![Hu says someone who's never done LLM RL scaling is "talking out of their ass"]({{ '/assets/images/my-beef-with-an-nvidia-research-scientist/after-block-2.jpg' | relative_url }}){: .centered width="450"}

I reposted these on my own X account.
If someone is going to criticize me, then let the world see.

Notably, Hu waited until _after_ blocking me to start writing like this.
It's much easier to insult someone who can't reply.
I am still blocked as of this writing.

Meanwhile, the preprint on alphaXiv and arXiv kept changing:
- [alphaXiv v3](https://www.alphaxiv.org/abs/2612.reinforce-k-asynchronous-rlv3), online when I first commented, said that PPO's KL-penalized variant "also leaves the ratio unclipped," but that its KL uses different probabilities.
- [alphaXiv v4](https://www.alphaxiv.org/abs/2612.reinforce-k-asynchronous-rlv4), uploaded ~3 hours later, said instead that it "resembles our loss in form only." That was the wording online when Hu told me, "we literally stated in the Related Work that our formula is similar to the PPO penalty. Not my fault if you didn't even read it."
- [alphaXiv v6](https://www.alphaxiv.org/abs/2612.reinforce-k-asynchronous-rlv6), uploaded ~20 hours after my comment, rewrote equation&nbsp;(6) in a form that looks less like PPO's but has the same gradient.
- [arXiv v2](https://arxiv.org/abs/2612.27713v2), uploaded ~39 hours after my comment (at which point I was already blocked), added Appendix D, which says that the REINFORCE-K loss "shares its form with PPO's KL-penalized objective (Schulman et al., 2017), which goes back to TRPO (Schulman et al., 2015)."

The authors still argue that their penalty serves a different purpose, but this is the exact PPO connection I asked them to state.
[Zhu Liang](https://x.com/paradite_) pointed out the TRPO connection.
Both belong next to equation&nbsp;(6), not on page 18.

## What Is Training-Inference Mismatch?

The whole debacle made me very curious.
Why was my stance so polarizing?
What elicited such a strong reaction from post-training researchers who claim I misunderstand "LLM RL"?

I decided to read more about the training-inference mismatch problem to verify my understanding.
Most likely, I would find some misconceptions, and I could learn from this experience to understand the other perspective.

**Google AI overview:**

> **Training-inference mismatch** is the gap between the probability distribution produced by a rollout/inference engine (like vLLM or SGLang) and the training engine (like FSDP or Megatron) under the same model weights—turning "on-policy" LLM reinforcement learning into effectively off-policy updates that can trigger gradient spikes or collapse.

What.

That's it??
Not only is this _exactly_ what I guessed in the thread—GPU-caused floating-point discrepancies between the training and inference token probabilities—but it even confirms that the mismatch generates off-policy data.
The preprint itself notes that "asynchronous rollouts are not on-policy" and that stale weights are another cause.
This is why I consider the KL-penalized objective to be essentially the same for both REINFORCE-K and PPO: both learn from off-policy data.

If what I said is mathematically true, then why did it stir such strong, mixed reactions?
I suspect there is a deeper culture clash going on here.
I come from an academic RL background myself: I completed my PhD at the University of Alberta and earned the Outstanding PhD Thesis Award.
When I think about computer science, I focus on general algorithms rather than their instantiations.
If an old idea is deployed in a new setting and it works, then that is nice to know from an engineering perspective, but it does not make the idea new.
This is what I meant when I said:

> "Your distinction between 'traditional' and 'modern' RL is simplistic and problematic. There is just RL."

I will die on this hill.
Newcomers to the field often fixate on implementation details such as reward tuning, batch size, and floating-point precision.
These are important considerations for successfully deploying RL in practice, but they do not constitute the study of RL itself.
They are effectively hyperparameters.
Tuning them is fine if we want better iterations of PPO or GRPO for training LLMs, but from an algorithms-research perspective, we are not moving the needle.
In fact, if we had a stronger appreciation for fundamental algorithms research, we probably wouldn't still be rehashing John Schulman's TRPO objective in 2026.

I probably struck a nerve with the scaling-law folks who believe RL is already a solved problem and that only engineering optimization remains.
Maybe it is true that scaling will continue to yield benchmark gains, and by all means pursue that if you are interested in it.
But make no mistake: the algorithms we use today are relatively simplistic (policy gradients plus Monte Carlo estimation), and we have barely scratched the surface of what is possible.
RL is not close to being "solved."

## Conclusion

The support I have received has been amazing.
My post about being blocked got over 300 likes on X—more than the paper's own announcement—which encouraged me to write this.
Thank you all.
I am especially grateful to those who publicly called for Hu to unblock me so we could resume a fair scientific discussion.
Sadly, he did not oblige.

I also want to thank the people who engaged in thoughtful debate with me.
I always welcome disagreement as long as it remains evidence-driven and respectful.
If I were afraid of disagreement, I wouldn't publish papers and I wouldn't share my views online.
Disagreement is how science works.
Perhaps Hu didn't get the memo.

In retrospect, this whole incident made for a rather entertaining Friday.
I never expected to have a research opp.
Let's all learn from this and laugh about it; life and work aren't fun if you take them too seriously.
