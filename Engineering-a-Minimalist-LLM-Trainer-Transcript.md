# Engineering a Minimalist LLM Trainer with Coding Agents — Transcript

- **Speaker:** Lequn Chen (Perplexity)
- **Event:** AgentSys, Seattle
- **Video:** https://www.youtube.com/watch?v=HEF5Lo88FxI
- **Length:** 38:19
- **Full event recording:** https://www.youtube.com/watch?v=R2nC9MUcgAU
- **Slides:** lotus-agentsys-2026-11-17.pplx.app

> Transcript taken from YouTube's transcript panel (auto-generated captions), with chapter headings from the video description.

---

## Chapters

| Time | Chapter |
|---|---|
| 00:00 | Intro |
| 01:25 | Why Build a New Training Framework (Megatron Pain Points) |
| 05:09 | Shifting Post-Training Dynamics & Hardware |
| 07:21 | Why We Deleted Pipeline Parallelism (PP) |
| 10:20 | Why We Deleted Input Padding |
| 12:35 | Designing Lotus from First Principles: eFSDP + EP |
| 16:01 | Scaling to 1M Context: All-Gather KV & KCP |
| 19:25 | Benchmarks: 2.0–4.1× Megatron on GB200 & NVL8 |
| 22:24 | NVIDIA CAKE Agent-Written Kernels & Vera Rubin |
| 23:53 | Building 100% with Coding Agents (Verification & Types) |
| 28:52 | Summary & Open-Source Plans |
| 30:09 | Q&A |

---

## 1. Intro

**[0:00]** Our next speaker is Lequn Chen. Lequn is joining us from Perplexity Frontier Research.
**[0:07]** He holds a PhD from the University of Washington under Arvind, and he
**[0:13]** is well known for his work on co-authoring FlashInfer,
**[0:18]** for which he received an MLSys Best Paper Award, and I'm very excited to hear about the work that you're doing now.
**[0:27]** Lequn. Thanks for the intro, and thanks Arvind for the nice talk.
**[0:32]** Yeah, I graduated from UW two and a half years ago, and Arvind was my advisor, and since then I joined Perplexity to work on inference.
**[0:41]** Then basically me and my colleague started to write our own inference engine, and then earlier this year, the inference part more or less settled down, so I started to work on training.
**[0:54]** So we write our own training framework. And today this talk will be about training frameworks.
**[1:02]** So basically, how we engineered a minimalist training framework,
**[1:07]** also taking into account the existence of agents, and also designing this framework for the agents and using the agents for developing this framework.

## 2. Why Build a New Training Framework (Megatron Pain Points)

**[1:25]** First of all, why do we even want to build our own
**[1:30]** training framework? Maybe you know Megatron is the de facto standard for training frameworks.
**[1:39]** But the problem is it's very, very hard to use and also very hard to build on top of Megatron.
**[1:45]** That is because for every new model support and every new feature, it's scattered around all the different repos and different forks, different PRs.
**[1:58]** And these features and PRs just take weeks to months to merge in. So all these features are very, very slow to adopt.
**[2:07]** And that is why, if you look at the popular frameworks these days, including for example Miles, they all have their own fork of Megatron.
**[2:18]** And we tried something else. So Megatron is very, very complicated.
**[2:22]** We tried something else. TorchTitan, which is PyTorch-native, was supposed to be much simpler, but it didn't deliver on this mission.
**[2:31]** So we tried running things on top of it, and building on top of it is still very painful.
**[2:38]** And why are these changes so hard to merge?
**[2:43]** First is all these training frameworks are trying to deliver too many features and they are trying to deliver too many combinations of features.
**[2:52]** So if you look at these individual features and try to implement them with the help of agents, they're actually quite easy to implement both in terms of time and in terms of the lines of code.
**[3:04]** But the reason why it's so hard to merge is because you need to check whether it works with other features or not.
**[3:11]** You need to check whether it works with other combinations of things. So that is a big problem for design, implementation, and verification.
**[3:21]** And also if you look at the tests, lots of the code branches, lots of the combinations of features are not tested at all.
**[3:30]** So you will run into the next problem: you will run into failures. Sometimes if you are lucky, you will run into the failure at startup, but in many cases you will crash at runtime.
**[3:43]** And in the worst case, you run into silent failures. Like you didn't even know it's wrong, it's just silently wrong.
**[3:53]** So these things actually happen a lot. And the third thing is Megatron and others try to expose too many tuning knobs. Like you have hundreds of tuning knobs that you need to tune.
**[4:05]** So even just getting the most basic config that can run would take a very, very long time to try out, even with the help of agents.
**[4:13]** Also that requires tons of GPU hours to tune these tuning knobs.
**[4:17]** This is not just a problem for the user, but also a problem for the developer, because think about when you want to implement a new
**[4:26]** feature, both you and your agents need to try it with other config knobs.
**[4:34]** So all these things just compound together. It's so hard to modify.
**[4:40]** So you might ask, okay, couldn't agents help with the development of Megatron and... Yes and no.
**[4:48]** So you can assume that agents can make things happen 100 times faster, but the problem is the combinations of features just grow exponentially. So this space is just so big.
**[5:04]** Even with the help of agents, you can't tackle it. Another interesting thing is the training dynamics have changed.

## 3. Shifting Post-Training Dynamics & Hardware

**[5:13]** So mostly we are looking at the post-training scheme, not the pre-training scheme. So post-training is very, very different from pre-training.
**[5:22]** And also in recent years we see many, many models being released, and these models have very different architectures, very different attention mechanisms.
**[5:30]** So you have sparse, you have linear, you have all the weird ways of cache compression. And even the MoE part is not standard.
**[5:40]** So with these models coming out every day, you need to support these models very fast, very fast. And the second thing is the workload change.
**[5:48]** So in pre-training, you pretty much have a very, very stable input size, and it's actually not that long in terms of each individual document.
**[5:57]** But in post-training, there are three things. One is the input length is dynamic.
**[6:04]** Basically every batch, the input length is dynamic. The second thing is the longest context can be very, very long.
**[6:12]** It can be 1 million for just one document. So it's a very long context thing.
**[6:17]** The third thing is you will have mixed lengths of the input. So it's very, very dynamic.
**[6:29]** And the next thing is about hardware. So hardware also evolved. In the past, we only had NVLink 8 systems like H100, H200.
**[6:40]** But now we have NVL72 on the Grace—on the GB200, GB300 Blackwell platform.
**[6:50]** And this is a very, very big scale-up domain, which is supposed to make things much, much faster. So when we are making the system design, we should take into account these kinds of fast interconnections.
**[7:02]** And then the last thing is these days with the help of agents, writing code is actually cheap. The time is mostly blocked on verifying the correctness of the code.
**[7:13]** So we need to optimize for faster iteration of features.

## 4. Why We Deleted Pipeline Parallelism (PP)

**[7:21]** And if you know about machine learning systems, you probably learned about pipeline parallel as one of the first parallelisms when you're starting these things.
**[7:31]** But in our practice, we found that it's actually very, very problematic. It's actually the root of problems for many, many things.
**[7:41]** So this is a pipeline, right? If you have a pipeline schedule, you can see you have some bubbles over there.
**[7:48]** And there are lots of smart people trying to combat these bubbles.
**[7:55]** And they come up with different ways to tune the pipelines.
**[7:59]** But the problem with these things is you need to tune for every
**[8:05]** new model, for every new hardware, even when you change the dataset, or even when the training framework changes a little bit, you still need to tune again.
**[8:13]** So this is very time consuming.
**[8:16]** And then the second thing is, in RL, your input data is much, much smaller.
**[8:23]** So for pre-training, a single global step is very, very big. But for RL, it can be very, very small.
**[8:32]** So this works against pipeline parallel, because you need enough
**[8:37]** micro-batches, you need enough tokens per global step in order to cover the bubbles.
**[8:45]** And then the last thing is, if you actually run Megatron with different parallelism configs, you'll find that the one that runs the fastest is actually without pipeline parallel.
**[8:57]** So in some sense, you are not going to run with pipeline parallel, but in the codebase you are still paying the tax of pipeline parallel.
**[9:05]** Why am I saying this is a tax? Because this pipeline parallel concept just pollutes the whole training framework. So this is purely a software engineering thing.
**[9:16]** In production, you want to maintain a codebase, right? But the problem is pipeline parallel just pollutes the whole thing.
**[9:23]** So a model just becomes several model parts.
**[9:26]** And also other entities like optimizers, checkpoint manager, these kinds of things, they all need to know about the pipeline stages.
**[9:37]** So these are concepts that only pipeline parallel should know, but they leak to the whole trainer.
**[9:44]** And then you lose lots of typing guarantees.
**[9:49]** Python already has very weak typing, and maybe you make some effort to try to strengthen the typing, but with pipeline parallel, you are forced to remove lots of typing just to make it work.
**[10:02]** And this means that lots of the mistakes that could have been detected during static type checking now have to be postponed to runtime.
**[10:14]** So this is a disaster for you and also for your agents.

## 5. Why We Deleted Input Padding

**[10:20]** And another problem of existing training frameworks is you have padding. This is a very surprising thing to me because I come from an inference background.
**[10:29]** For inference, ever since 2022, everybody does continuous batching. Nobody does padding anymore.
**[10:37]** You just pack all the input tokens together.
**[10:39]** But very surprisingly, today if you look at training frameworks, when you look into the documents, padding is still the default.
**[10:50]** And in fact, if you try to turn on variable-length support, you will find that they warn you it will incur extra overhead.
**[11:00]** This is not understandable to me because padding just wastes so much computation.
**[11:09]** For the linear layer, you have linear waste. For the attention layer, you have quadratic waste.
**[11:15]** And it's even worse for MoE, because all those padding tokens will be routed to the same expert, which causes a huge imbalance in that expert, which slows the whole thing down.
**[11:28]** And some clever people try to battle this kind of wasted computation, so they come up with very clever optimizations.
**[11:37]** But the problem is, if you don't pad from the beginning, then you don't need to deal with these kinds of things at all, right? You don't have to fix a nonexistent problem.
**[12:00]** Is that true, or... I think this is also a known problem. So this is more like, let's say...
**[12:14]** So I mean, you still have to do padding... Yeah, yeah. But you can actually clear the order... So I mean, let's say you want to train with 8K, right?
**[12:23]** But maybe not all of your documents are 8K.
**[12:26]** Maybe some of them are 7K, some of them are 4K, right? Then you have this padding.

## 6. Designing Lotus from First Principles: eFSDP + EP

**[12:35]** Yeah, that's why we decided, okay, we should build our own training framework.
**[12:38]** So basically you can start from some basic, maybe first principles, and then derive a good
**[12:49]** solution. So most of all, we want to design for training a multi-trillion model. And we want to design for 1 million context, this kind of long context.
**[12:59]** And also we want to utilize the NVL72 scale-up network. And we don't want to offload too many things to CPU memory.
**[13:09]** And that is the high-level design goal.
**[13:12]** And if you think about this design goal, and if you think about the most conservative way of using GPU memory, one parameter would need 18 bytes of GPU memory.
**[13:24]** And for a one-trillion-parameter model, this is more than what a single rack of GB200 NVL72 can host.
**[13:33]** So which means that our design of this parallelism needs to scale across multiple racks.
**[13:42]** And luckily these days, all these big model architectures,
**[13:48]** they are MoE models. And the experts occupy 98 percent of the weights.
**[13:55]** Which means that as long as we can fix the problem of MoE, then you can fix most of the problem. And how do we deal with MoE?
**[14:04]** It's actually very simple. You do eFSDP plus EP.
**[14:08]** So basically you shard a single expert across
**[14:14]** racks. And then eFSDP allows you to do the All-Gather
**[14:19]** at the layer boundary so that within each rack you have the whole
**[14:24]** expert weight. And then you can confine your MoE computation and communication within the NVL72 domain. So we don't need any changes to the expert parallelism kernel.
**[14:35]** We don't need changes to the MoE kernel. It just works as is.
**[14:42]** Then if you think about the difference between pipeline parallelism and this eFSDP scheme, they both have wait.
**[14:51]** So if you think about where this wait is coming from: in pipeline parallelism, the wait is these bubbles.
**[15:00]** They are baked into this schedule.
**[15:02]** So this is structural. As long as you have this pipeline, you have this wait. And it's different for eFSDP because eFSDP is more about whether your computation can cover your communication.
**[15:16]** So if you have enough computation, then your communication can be overlapped.
**[15:21]** So the question turns into: how many tokens do I need in order to cover the communication so that the eFSDP communication basically becomes free?
**[15:32]** And if you do some simple math, you will find out it's actually very, very few.
**[15:37]** You just need a few thousand, maybe 4,000 to 5,000 tokens per GPU, then you can cover the eFSDP communication cost.
**[15:44]** Then you basically don't have any overhead.
**[15:48]** Whereas for the pipeline, you still have all these bubbles over there, and it's very rigid.
**[15:58]** So that's about the expert part. Another challenge is: how do you deal with 1 million context?

## 7. Scaling to 1M Context: All-Gather KV & KCP

**[16:06]** This is much harder because for 1 million tokens, you cannot put it on a single GPU. So the solution is actually also very simple.
**[16:18]** You just use context parallelism to spread it across more GPUs, like 32 or 64 GPUs.
**[16:25]** Then each GPU just holds 16K or 32K tokens.
**[16:29]** That's totally doable. And there are actually many different ways to implement context parallelism. So you have Ring Attention,
**[16:39]** which requires you to pass some intermediate results between the ranks. And also it requires a big change to the attention kernel.
**[16:50]** That's one way. Another way is called Ulysses. It's actually also called Head CP.
**[16:57]** So basically you shard them by the attention head, and you do a transpose when you do the attention, and then transpose back to sequence sharding.
**[17:09]** The third way is All-Gather: basically everybody holds a segment of the Q, and also we compute its K and V, and then we do All-Gather to exchange the global KV.
**[17:21]** Now you have your own Q and global KV, you just do regular attention.
**[17:26]** And eventually we just picked this All-Gather one. It's very simple to
**[17:31]** implement, because all you need to implement is All-Gather, which is already built into PyTorch, so it's very simple to implement.
**[17:41]** Second thing is, it doesn't enforce any limits on the head count.
**[17:46]** If you use Ulysses, then your number of heads needs to
**[17:52]** be divisible by CP, so in many cases that's not going to happen, because you only have so many heads, so that's not going to work.
**[18:01]** And also All-Gather doesn't require any changes to the kernels.
**[18:06]** And lastly, this All-Gather scheme also agrees with the model
**[18:12]** evolving trend, in the sense that all the models are trying to use smaller and smaller KV cache, so they are going to compress the cache size.
**[18:21]** So that means for this All-Gather KV, because we are communicating the KV cache, right? So this size is getting smaller and smaller as the model evolves.
**[18:31]** So this agrees with the inference trend, which is very good. And another thing is, it also works for linear attention.
**[18:38]** For linear attention, basically you can use state-passing
**[18:45]** style linear attention, which is covered in the KCP method, and what it's built
**[18:50]** on is also All-Gather. So this thing works for traditional softmax attention, and also works for linear attention.
**[18:57]** So it's very universal, very easy to implement, and we benchmarked it—it's very fast.
**[19:06]** Yeah, to sum up the parallelism scheme: we have two meshes, one device
**[19:11]** mesh for the dense parameters, one device mesh for the expert parameters,
**[19:17]** and we use eFSDP and EP for the MoE part, and use CP to deal with the long context.

## 8. Benchmarks: 2.0–4.1× Megatron on GB200 & NVL8

**[19:25]** And let me show you some results. So this is running SFT on a GB200 cluster.
**[19:34]** We are comparing three things. One is a third-party LoRA training service. And then the second thing is Megatron, which is the de facto standard.
**[19:44]** And lastly is our training framework, Lotus. And if you look at this middle panel, this is the GLM-5.3-Flash model.
**[19:52]** You can see we are like four times the speed of Megatron. So this is really, really fast. And next is about long context.
**[20:02]** At longer context, we are much faster than Megatron. And at 1 million context, Megatron doesn't even run.
**[20:14]** And also, although I have been talking about NVL72, this design also works on NVL8 systems.
**[20:24]** If you think about the difference between NVL8 and NVL72 systems, first of all, their compute chips also have some differences.
**[20:34]** So B200 and GB200, they are mostly different in the power cap.
**[20:40]** So B200 only has 1,000 W, whereas GB200 has 1.2 kW. So it's mostly coming from the power cap.
**[20:51]** Which means that if you do some measurement and some study,
**[20:56]** you can find that B200 can mostly achieve 90% of the speed of GB200 without accounting for the difference in NVLink.
**[21:05]** And then with some simple changes, our training framework can achieve about 90%
**[21:11]** speed. So this is very close to the bare chip difference between the NVL8 and NVL72 systems.
**[21:19]** And the only two things that we need to make: first is we need to
**[21:24]** do this two-step CP scheme on the system, because we want to expand
**[21:29]** the CP domain to CP32 or even CP64, right? But the problem is the high-speed connectivity domain, the NVLink domain, only spans eight, which means that you need to
**[21:39]** do something two-step, so you need to use both, and this scheme works much better.
**[21:50]** The second thing that we need to change is actually not a change—it's only some recommendation in the configs, that is, the
**[22:00]** tokens per GPU per micro-batch needs to be larger. This is
**[22:06]** just because it is slower, so you need more tokens to cover the
**[22:12]** eFSDP cost. So as a comparison, with NVL72 you just need 4K tokens, or even less if you stay completely within the NVLink domain.

## 9. NVIDIA CAKE Agent-Written Kernels & Vera Rubin

**[22:24]** And also we have a collaboration with NVIDIA, the CAKE team, which is led by—
**[22:34]** He gave a talk last time here. Yeah, so these are a group of
**[22:40]** kernel experts. They drive agents to write very fast kernels, and this gives us another 40% boost end-to-end. So this is an end-to-end boost, this is a huge boost.
**[22:51]** We are not talking about kernel benchmarks, we are talking about end-to-end, so this is very big.
**[22:57]** And then lastly, we also partnered with NVIDIA to get some early access,
**[23:03]** and our framework is very easy to adapt to the new hardware, and it just shows about 1.8 times the speed.
**[23:16]** And also besides performance, we also take numerical correctness very seriously.
**[23:22]** So we found lots of problems in well-established open-source libraries, like in FlashAttention and in PyTorch.
**[23:31]** We even found some problems in the Miles framework when we were doing some comparison against them.
**[23:38]** So I'm not going to talk about these numerical issues, but we take these things very seriously. So we are more accurate than any other framework.
**[23:48]** And lastly, I'm going to briefly mention how we...

## 10. Building 100% with Coding Agents (Verification & Types)

**[23:53]** Yeah, lastly I'm going to talk about agents, right? Because it doesn't make sense to write code manually anymore these days.
**[24:03]** I don't know why you guys are still laughing. This is true. So this setup is actually very simple.
**[24:11]** My setup is very simple. So basically I have a for loop that just calls the harness.
**[24:17]** And the only small thing that I make is I try to organize the
**[24:22]** folder in a way that I can interact with agents, and also agents can interact with their future sessions more easily.
**[24:30]** So I have an instruction folder that puts all my inputs in there, and then if the agents have questions for me or have decisions that I have to make,
**[24:39]** they'll put them into the questions folder, and then they will leave some notes in the notes folder for me to read and also for future agents to read.
**[24:48]** And that's all. That's the very minimal setting for the agent loop.
**[24:51]** And for a big project like writing a training framework from scratch, or for researching a topic, this kind of loop I found is very useful.
**[25:02]** And then, how do you make sure that the agents don't make too much slop?
**[25:11]** I think the answer here is you should revisit software engineering basics.
**[25:19]** I feel software engineering is even more important these days.
**[25:24]** Because software engineering used to just limit how many mistakes a junior engineer can make. But these days it's limiting how many mistakes agents can make.
**[25:35]** And agents can make mistakes way faster and make way more
**[25:40]** mistakes, right? So we want to use some basic principles to limit
**[25:46]** this thing. So first of all, we want to limit the space of the features. You don't want to support the combinations of everything.
**[25:56]** You want to make very opinionated choices. So you are the expert. You are the one building this software. You should know best.
**[26:04]** When you implement a new feature, you shouldn't leave three or four different choices for the users to pick.
**[26:12]** You should find the solution that works best and just implement that.
**[26:16]** Or another way to think about it is you can ask agents to implement all the different candidate implementations, compare them, and find the best solution, and you only merge that in.
**[26:27]** Just merge in one solution.
**[26:29]** And you are not going to expose those config knobs, otherwise users need to tune them, and also in the future when agents implement new features, they also need to tune them.
**[26:41]** So don't expose too many features, don't support too many combinations, don't expose that many config knobs.
**[26:50]** Second, you want to build software layer by layer.
**[26:56]** You want to think about the boundary of each component and then compose these components together.
**[27:04]** You can write unit tests for each component and test the interactions between the components, and build up your software
**[27:13]** layer by layer. You write tests layer by layer and build up trust in your correctness layer by layer. So this is just pure software engineering.
**[27:22]** You should just revisit books written 20 or 30 years ago. These are basic ideas.
**[27:31]** And the reason why I want to do this is if you try to make a very big component,
**[27:40]** then you have lots of if statements, and you need to test for all these branches, and that is exponential execution paths that you need to test for. That is not going to happen.
**[27:52]** Whereas if you compose things up, then these tests just increase linearly. So that's more testable.
**[27:59]** And lastly, we want to make use of type systems. So we really want to emphasize the type system.
**[28:08]** With a type system, lots of mistakes are actually not representable.
**[28:14]** If you read the Rust book,
**[28:19]** it will teach you lots of good patterns to avoid mistakes
**[28:25]** being representable. Basically, you can use enum types or you can use sum types and things like that.
**[28:32]** And this is another example of the type system.
**[28:37]** Basically, you can leverage associated types, a concept from Rust, and try to make code that works better for the model definition.
**[28:48]** And yeah, that's all I want to talk about today.

## 11. Summary & Open-Source Plans

**[28:52]** Basically, the reason why we wanted to do this is just because the existing solutions are bad. And we built a very simple solution.
**[29:00]** Basically, FSDP, EP, and CP—three kinds of parallelism.
**[29:05]** We don't have PP, we don't have TP, and we also don't have the input tokens. And it's two to four times faster than the
**[29:14]** state of the art. It's designed with agents in mind, and agents built 100% of it. That's all.
**[29:21]** And we are going to open source this project very soon.
**[29:25]** But instead of open sourcing the code itself, I think more value comes from the methodology—how we engineer these things—and also the agent workspace.
**[29:37]** Because I believe that if we open up these partial results, then the research community, like in universities, you probably don't have access to
**[29:47]** a big cluster, but our partial results can probably provide some data points
**[29:53]** for your research. And maybe if you have some good research ideas, you create an issue, and then I can run the loop for you and publish these results to you. Yeah, that's it.
**[30:04]** Thank you. So it looks like we have a few minutes for any questions, and then we'll have more discussion afterwards.

## 12. Q&A

**[30:32]** This is actually a little hard to evaluate fairly, because there are many ways that things are hard to merge.
**[30:44]** I think organizational issues are another big problem. For example, our team is smaller. We only have five people.
**[30:51]** Everything we do can be faster than a big organization.
**[30:56]** I think the bigger question that I'm trying to ask here is how much of the slowness actually comes from the software design?
**[31:09]** Because that's what you started with. Yes. Yes.
**[31:27]** This will be hard to evaluate because this is all about humans reviewing the changes.
**[31:35]** You can probably evaluate the lines of code that changed. But that itself doesn't tell you the whole story.
**[31:46]** So you have basically narrowed down a lot of the knobs that might be in Megatron—what was the decision-making process, like how did you pick which ones?
**[31:56]** I mean, like, test and set?
**[31:59]** Yeah. So basically one example is CP, right? So I showed you a few schemes for CP right here,
**[32:09]** right? Basically the idea here is you ask agents to implement all of them, and you run on the workload that you care about, you run benchmarks,
**[32:18]** you find out, oh, this one is the easiest to implement and also the fastest, then you just keep this one.
**[32:27]** So you did this for a lot of the knobs? Yes, because these days implementing things is very, very fast as long as you don't merge into main.
**[32:37]** Right, if you want to merge into main, you still need to spend some time looking into the code to make sure that it follows my engineering principles, agrees with my design, that kind of thing.
**[32:50]** But if you just want to implement a feature and see how fast it runs, then yeah, agents can just do it very well.
**[32:57]** So maybe I can follow up with this question, if you don't mind, which is: do you advocate having a single framework,
**[33:06]** or is it better to just have, you know, you have this minimalistic framework, and then I come along and say I want this instead,
**[33:15]** I just have this and I'm just working on that—like, is there any value I...
**[33:22]** in kind of making—especially with coding agents—everyone has their own framework and so on and so on? Yeah, that's a very good question.
**[33:30]** I also don't have a 100% sure answer on this, but I have a few thoughts on this.
**[33:38]** One is you don't want to write everything from scratch
**[33:43]** for every new model, every new feature that one has, because otherwise all those common features that you previously validated, you need to validate them again.
**[33:53]** For example, if you think about an inference engine, you are talking about KV cache management, you are talking about how you do the prefill design, these kinds of big features.
**[34:01]** If you write everything from scratch again, then you need to validate these things again. So that actually slows things down.
**[34:08]** Because it's easy to come up with an implementation, but do you have the confidence to put this into production?
**[34:17]** Right? So this actually slows things down.
**[34:20]** But also maintaining a framework that has all the features is also kind of slow, right?
**[34:28]** So it's more like you want to come up with some good abstractions of basic building blocks and then try to build on top of them.
**[34:38]** And everybody has their own unique workload that they care about.
**[34:44]** That is why when I open source this project, I don't want to claim this to be a production-ready framework unless your production case is exactly the same as ours.
**[34:56]** So the more meaningful thing of this project is actually to serve as a reference. So if you do need a training framework for yourself,
**[35:06]** you can ask your agents to refer to this design and then you can build your own. Right? One more question.
**[35:13]** You mentioned really briefly that if you break things into composable architectures, then the tests are linear as well.
**[35:21]** Could you say a little bit more about that?
**[35:26]** Yes, in the sense that, let's say you have combinations of two features, right? And
**[35:36]** if you build them in a completely coupled
**[35:42]** way, then you need to test for different branches, right? Whereas if you try to find the boundary of the different features and compose them, then you can test them individually.
**[35:57]** But you still have to test the combinations of them, right? But you don't have to test for every variant. Let me think of a concrete example.
**[36:05]** Let's say you have a model checkpoint saver. And let's say it has two parts.
**[36:11]** One part is to export model weights from the existing model, model states. That's the first feature it has.
**[36:20]** The second feature it has is to export to different storage.
**[36:25]** So you can imagine you export to a local file system, you export to S3, you export to NFS, something like that. So you have different storage layers, right?
**[36:37]** And if you think about the model, like you have different models. You have DeepSeek, you have GLM, you have different models.
**[36:43]** And if you think about the combinations of them, that's N models times M storage
**[36:49]** backends, right? If you couple this in a single function, then you need to test for these N times M combinations.
**[36:57]** Whereas if you abstract out the common protocols, common contracts of these two components—one for exporting weights and two
**[37:07]** for the storage backend— and when testing this save_checkpoint function,
**[37:16]** you just need to test each individual model's export-weight contract,
**[37:21]** and also you need to test each individual storage backend, right? And when you're actually testing out this function,
**[37:31]** you just use a fake component for the model and also a fake component for the storage backend.
**[37:40]** Then that's just one more test for this single save_checkpoint. Um...
**[37:46]** Oh, so you're abstracting all of the storage to a single API that is in the same schema.
**[37:54]** Right. You want to figure out what the contract of these components is. Yes, and then you can replace it with a fake.
**[38:05]** Well, I know there are sure to be more questions for both of our speakers, but we'll save that for discussion over dinner. Yeah, thank you so much.
**[38:13]** Let's give one more round of applause to both of our speakers tonight.
