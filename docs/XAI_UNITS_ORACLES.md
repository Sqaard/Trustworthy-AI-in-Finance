# Part 5 model oracles and XAI-Units

Part 5 defines the truth against which an attribution method is evaluated.

## Interventional time-player game

For a fixed model (f), input (x), baseline (b), and player set (N), an absent coalition member is replaced by its baseline value. The exact Shapley value for player (i) is

\[
\phi_i(f,x,b)=\sum_{S\subseteq N\setminus\{i\}}
\frac{|S|!(|N|-|S|-1)!}{|N|!}
\left[f(x_{S\cup\{i\}},b_{-S\cup\{i\}})-f(x_S,b_{-S})\right].
\]

The implementation enumerates coalitions for small windows and provides a closed-form linear oracle. Baseline, replacement rule, and player partition are part of the unit specification.

## Transparent models

The first model family contains fixed linear windows and a two-player bilinear interaction model. These models are intentionally simple. They let us test completeness and interaction allocation before adding neural predictors.

For the linear model

\[
f(x)=c+\sum_t w_t x_t,
\]

the exact time attribution is (\phi_t=w_t(x_t-b_t)). If the observed input is an additive sum of Pattern Bank components, the mechanism-level attribution is the sum of the component contributions under the same weights.

## Four separate ground truths

Each `XAIUnit` stores

1. the generated observed path,
2. the fixed model response,
3. exact time-player attribution,
4. exact hidden-mechanism attribution.

This prevents a common evaluation error where a detector mask is treated as the model's true contribution. The hidden mechanism attribution is meaningful only for a declared model and intervention semantics. Part 10 will compare it with a counterfactual representation error under the same game.
