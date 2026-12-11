---
layout: post
title: "This post was written by an LLM*—but which one?"
tldr: Telling 18 LLMs apart is hard because their embeddings mostly encode the topic. Subtracting each prompt's average embedding removes it and lifts our best classifier from 34% to 49% balanced accuracy, even when the prompts have to be recovered by clustering.
---

<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js" async></script>

## 1. Introduction

More and more content on the web is created by generative AI, predominantly by large language models (LLMs): by mid-2025, around 35% of newly published websites were AI-generated or AI-assisted \[1\]. These models differ from one another on many dimensions. One distinction is that AI labs that create the models are often the only overseers of their training, so the model may reflect the biases, social norms and cultures of those labs or of their training data. There are a number of reasons why knowing which model produced a piece of text would be beneficial. For example, we might want to hold AI labs accountable for misuse of their models, or we might want broader context when deciding whether to trust the information in a piece of text, just as we do with human-generated content. 

## 2. Dataset & Challenges

But author attribution for LLMs is not an easy task. Our work uses a publicly available Kaggle dataset from the “Name That LLM” challenge \[2\], in which 18 different models from 6 different LLM providers each answer the same 150 prompts. By now, most of us know about certain quirks that LLMs tend to show in their writing, like the em dash (—) in OpenAI models \[3\]. Therefore, we started by investigating whether such stylistic cues can inform our predictions (Figure 1). 

![Figure 1. Quote-style heatmap]({{ site.baseurl }}/assets/blog/2026/group8/fig1_quote_style.png)

It turns out they are very powerful predictors of the model family, but they contain no information that helps tell models apart *within a family*. This is both good and bad news: good, because all Anthropic models \[4\], for example, use straight quotes (") rather than curly ones (“), and bad, because *all* Anthropic models use straight quotes rather than curly ones. On top of that, certain less mainstream models tend to show stylistic patterns very similar to those of the mainstream ones (Figure 2). We can see that Qwen \[5\] and Kimi \[6\] have overall stylistic profiles similar to the OpenAI family (even though their quote use differs), and GLM \[7\] is similar to the Anthropic family. This might hint that some of these models are distilled \[8\] from the mainstream AI labs' models, a practice that has been publicly reported \[9\], which even further complicates our task. So what else can we use?

![Figure 2. Model profiles in style space (PCA)]({{ site.baseurl }}/assets/blog/2026/group8/fig2_model_profiles.png)

## 3. Embeddings

Think of it this way: if you had to guess who wrote a quote out of many possible authors, where would you start from? Well, if you thought of the topic, you are not alone. Sentence embeddings would agree\! Embedding models are trained to place texts with similar meaning close together. Punctuation and quote style barely move a text's meaning, so they get less weight. And this makes sense intuitively, right? A sentence about climate is more likely attributable to Greta Thunberg than to Cristiano Ronaldo, so topic seems like a good proxy for authorship. 

Does this mean embeddings would solve all our problems and win us the kaggle challenge? Unfortunately, no. Every model answers the same 150 prompts, so topic tells you nothing about the author. Yet it dominates general-purpose embeddings such as fastText \[10\] and Qwen3 \[11\]: the prompt explains 63–74% of their variance, the author only 2–4% (Fig. 3).

![Figure 3. Variance by topic and author]({{ site.baseurl }}/assets/blog/2026/group8/fig3_variance_topic_vs_author.png)

We therefore tried representations less reliant on topic. LUSR is a style embedder built for AI-text detection \[12\], and only 25% of its variance is topic. We also probed Qwen3-0.6B-Base at different depths, since different layers encode different features \[13\]. Its middle layer beats its last one (34.2% vs 28.9% balanced accuracy\*\*) and, by far, Qwen3-Embedding \[14\], its version fine-tuned for semantic similarity (16.1%). Middle layers might keep surface features that the last ones discard in favour of next-token prediction \[13\]. Still, LUSR and the middle layer both got stuck around 35%, too close for our tests to tell apart.

Learned embeddings beat the hand-crafted features baseline, but we were still not satisfied with the results, until a simple idea came to us: what if we could eliminate the topic component altogether? That would be amazing\! But how ?\! What is "topic"? And how do we extract it?

## 4. The Trick

Many tricks for removing topic exist in the literature, such as masking topic words \[16\] or training style embeddings that ignore content \[17\]. But each adds its own assumptions about where the topic lives and if it failed we couldn't tell whether our intuition was wrong or we just made the wrong assumptions. Our dataset offered something simpler. Every prompt is answered by all 18 models, so the average of their 18 embeddings is a decent estimate of "this prompt's topic". We subtract it from each answer:

$$
\tilde{x}_i = x_i - \frac{1}{|P_i|} \sum_{j \in P_i} x_j
$$

where $$P_i$$ is the set of answers to the same prompt as text $$i$$. This removes the topic, and anything else all 18 models share. What is left is how this author differs from the others on the same prompt. Centring uses prompt IDs only, never author labels, so no label information leaks into the test folds. Figure 4 shows the result in a UMAP projection \[18\]: before centring, texts cluster by prompt; after, by model family.

![Figure 4. UMAP before and after centring]({{ site.baseurl }}/assets/blog/2026/group8/fig4_centring_embeddings.png)

This simple trick raises balanced accuracy by 8 to 15 points for every representation we tried (Fig. 5), and the posterior probability that the gain exceeds 1 point is 1.00 every time. Our best system, the centred middle layer of Qwen3, goes from 34.2% to 48.7%, and holds at 48.1% on 30 unseen test prompts. Centring also reshuffles the ranking: Qwen3's middle layer now clearly beats LUSR (48.7% vs 44.1%). Our reading is that Qwen3 had the author cues all along, buried under topic. Centring triples its author share (3% to 9%, Fig. 3), while LUSR, which had less topic to remove, goes from 17% to 22% and gains least. 

![Figure 5. Centring gains]({{ site.baseurl }}/assets/blog/2026/group8/fig5_centring_gains.png)

## 5. When the Trick breaks

But our most significant source of accuracy, prompt centring, relies on our ability to identify which text belongs to which prompt. This works well for our challenge and dataset, where we have a prompt ID and a response to the same prompt for each author. However, in real-world scenarios, you will usually not have access to the prompt that the LLM was given.

One solution to this problem is prompt recovery by clustering. The idea is simple. As answers to the same prompt tend to be about the same thing, they should sit close together in a topic-embedding space, regardless of which model wrote them. We embedded every text using the general-purpose Qwen3-Embedding model (unlike our classifier's Qwen model, it captures topic, not style) and then clustered them hierarchically using average linkage on cosine distance. We did not tell the clustering algorithm how many prompts to expect. Instead, we cut the tree at a fixed distance chosen from the training split, meaning the method can be used with test sets of any size.

The groups returned were almost perfect. Each of our 50 cross-validation folds contains 24 prompts and the clustering identified 26.5 groups on average. Across all folds, only 5% of prompts were split over two or more groups, and just 4 groups mixed texts from two prompts. Using our recovered clusters instead of the true IDs gives a balanced accuracy of 48.3% (47.6% on the 30 unseen test prompts). So recovering the prompts costs nearly nothing, meaning that almost all of the 14.5-point gain achieved through centring survives without the prompt IDs.

What if we don’t have 18 texts to obtain an average, prompt-specific embedding (see Fig. 6)? With a single text per prompt, the text becomes its own mean, so centring results in a zero vector. The classifier then obviously performs no better than at random. Using two responses to get the prompt's average vector results in a score 4 points below the 34.2% achieved without centring. Three texts is the break-even point, which is already enough to beat no centring by 3.0 points in 45 out of 50 folds. With four texts it wins in 49 out of 50 folds, and from six onwards in every single fold.

![Figure 6. Texts per prompt]({{ site.baseurl }}/assets/blog/2026/group8/fig6_texts_per_prompt.png)

With fewer texts per prompt, it is clear that there is less evidence to suggest that the texts belong together. This could lead to the assumption that unsupervised clustering becomes more difficult. However, recovering the prompts by clustering incurs a cost of only 0.3–0.8 points at every group size from two texts up (see Fig. 6). Therefore, the limiting factor is not knowing the prompt IDs, which clustering can recover almost for free. The limiting factor is how many texts you have per prompt. With three or more, centring pays off with or without IDs. With one or two, it hurts either way.

## 6. \*One question remains: which LLM wrote this blog post?

As a final test, we ran our best classifier on this blog post (without centring, since there is only one text). There is one catch: we actually wrote it ourselves, and "human" is not one of the 18 authors the model knows. It always has to select one of the 18 LLMs. Nevertheless, here is who it thinks wrote this post: 80.4% claude-opus-5, 7.9% glm-5.3-flash, 5.9% glm-5.3, 2.2% claude-opus-4-8 and 1.7% gemini-3.1-pro-preview. Take these numbers with a grain of salt: with no "human" option, the model had to give the full 100% to some LLM. However, it does pose an open question: will all our writing styles become 'clauded', 'slopped' or whatever you may call it, if the text we consume is dominated by the output of a few language models? 

\*\*Balanced accuracy is the mean recall over classes; chance is 5.6% with 18 classes. To compare two systems we use the Bayesian correlated t-test \[15\], which corrects for the overlap between cross-validation training sets. We run it on 5-fold cross-validation repeated 10 times (50 folds), with a region of practical equivalence (ROPE) of ±1 percentage point.

## 7. Bibliography

\[1\] Dolezal, J., Alam, S., Graham, M., & Bohacek, M. (2026). *The impact of AI-generated text on the internet*. arXiv. [https\://arxiv.org/abs/2604.26965](https://arxiv.org/abs/2604.26965)

\[2\] Yan, Y., Plomecka, M., & Oldacre, A. (2026). *Name That LLM* \[Data set\]. Kaggle. [https\://www\.kaggle.com/competitions/name-that-llm](https://www.kaggle.com/competitions/name-that-llm)

\[3\] OpenAI. (n.d.). *All models*. OpenAI API documentation. Retrieved December 10, 2026, from [https\://developers.openai.com/api/docs/models/all](https://developers.openai.com/api/docs/models/all)

\[4\] Anthropic. (n.d.). *Models overview*. Claude Platform Docs. Retrieved December 10, 2026, from [https\://platform.claude.com/docs/en/about-claude/models/overview](https://platform.claude.com/docs/en/about-claude/models/overview)

\[5\] Alibaba Cloud. (n.d.). *Model list*. Alibaba Cloud Model Studio. Retrieved December 10, 2026, from [https\://www\.alibabacloud.com/help/doc-detail/2840914.html](https://www.alibabacloud.com/help/doc-detail/2840914.html)

\[6\] Moonshot AI. (n.d.). *Model list*. Kimi API Platform. Retrieved December 10, 2026, from [https\://platform.kimi.ai/docs/models](https://platform.kimi.ai/docs/models)

\[7\] Z.ai. (n.d.). *Overview*. Z.AI Developer Document. Retrieved December 10, 2026, from [https\://docs.z.ai/guides/overview/overview](https://docs.z.ai/guides/overview/overview)

\[8\] Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the knowledge in a neural network*. arXiv. [https\://arxiv.org/abs/1503.02531](https://arxiv.org/abs/1503.02531)

\[9\] Anthropic. (2026, February 23). *Detecting and preventing distillation attacks*. [https\://www\.anthropic.com/news/detecting-and-preventing-distillation-attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)

\[10\] Mikolov, T., Grave, E., Bojanowski, P., Puhrsch, C., & Joulin, A. (2018). Advances in pre-training distributed word representations. In *Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC 2018\)*. [https\://aclanthology.org/L18-1008/](https://aclanthology.org/L18-1008/)

\[11\] Yang, A., Li, A., Yang, B., Zhang, B., et al. (2025). Qwen3 technical report. arXiv. [https\://arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

\[12\] Rivera Soto, R., Chen, B., & Andrews, N. (2026). Unsupervised style representation learning for AI-text detection via paraphrase inversion. arXiv. [https\://arxiv.org/abs/2606.10099](https://arxiv.org/abs/2606.10099)

\[13\] Skean, O., Arefin, M. R., Zhao, D., Patel, N., Naghiyev, J., LeCun, Y., & Shwartz-Ziv, R. (2025). Layer by layer: Uncovering hidden representations in language models. In *Proceedings of the 42nd International Conference on Machine Learning* (PMLR 267, pp. 55854–55875). [https\://proceedings.mlr.press/v267/skean25a.html](https://proceedings.mlr.press/v267/skean25a.html)

\[14\] Zhang, Y., Li, M., Long, D., Zhang, X., et al. (2025). Qwen3 Embedding: Advancing text embedding and reranking through foundation models. arXiv. [https\://arxiv.org/abs/2506.05176](https://arxiv.org/abs/2506.05176)

\[15\] Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: A tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning Research, 18*(77), 1–36. [https\://jmlr.org/papers/v18/16-305.html](https://jmlr.org/papers/v18/16-305.html)

\[16\] Stamatatos, E. (2017). Authorship attribution using text distortion. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics* (pp. 1138–1149). [https\://aclanthology.org/E17-1107/](https://aclanthology.org/E17-1107/)

\[17\] Wegmann, A., Schraagen, M., & Nguyen, D. (2022). Same author or just same topic? Towards content-independent style representations. In *Proceedings of the 7th Workshop on Representation Learning for NLP* (pp. 249–268). [https\://aclanthology.org/2022.repl4nlp-1.26/](https://aclanthology.org/2022.repl4nlp-1.26/)

\[18\] McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. arXiv. [https\://arxiv.org/abs/1802.03426](https://arxiv.org/abs/1802.03426)

## 8. AI use

We used Claude, through Claude Code, as an assistant for four tasks: creating figures, optimising the scripts we ran on GPUs, support with writing code, and formatting references. All analyses, experimental design, results and conclusions are our own.
